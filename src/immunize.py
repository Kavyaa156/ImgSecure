from typing import Callable, Optional, Tuple

import clip
import lpips
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
import torch
import torch.nn.functional as F
from torchvision import transforms

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(device: torch.device):
    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad_(False)

    # 'alex' matches your quality_tuning.py setup
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    return clip_model, lpips_fn


def normalize_for_clip(img_01: torch.Tensor, device: torch.device) -> torch.Tensor:
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    return (img_01 - mean) / std


def clip_embedding(
    model, img_01: torch.Tensor, device: torch.device, normalize: bool = True
) -> torch.Tensor:
    feat = model.encode_image(normalize_for_clip(img_01, device))
    return F.normalize(feat.float(), dim=-1) if normalize else feat.float()


def compute_image_metrics(
    clean_01: torch.Tensor,
    adv_01: torch.Tensor,
    lpips_fn,
    clip_model,
    device: torch.device,
) -> dict:
    clean_np = clean_01.squeeze(0).detach().cpu().permute(1, 2, 0).numpy()
    adv_np = adv_01.squeeze(0).detach().cpu().permute(1, 2, 0).numpy()

    psnr_val = float(calc_psnr(clean_np, adv_np, data_range=1.0))
    ssim_val = float(calc_ssim(clean_np, adv_np, data_range=1.0, channel_axis=-1))

    with torch.no_grad():
        # LPIPS expects inputs in [-1, 1] with shape (N, 3, H, W)
        lpips_val = float(
            lpips_fn(clean_01 * 2.0 - 1.0, adv_01 * 2.0 - 1.0).item()
        )
        e_clean = clip_embedding(clip_model, clean_01, device)
        e_adv = clip_embedding(clip_model, adv_01, device)
        cos_sim = float(F.cosine_similarity(e_clean, e_adv, dim=-1).item())

    return {
        "cosine_sim": cos_sim,
        "psnr_db": psnr_val,
        "ssim": ssim_val,
        "lpips": lpips_val,
    }


def pgd_cloak(
    clean_01: torch.Tensor,
    clip_model,
    lpips_fn,
    device: torch.device,
    eps: float,
    alpha: float,
    steps: int,
    lambda_lpips: float = 0.0,
    seed: int = 42,
    on_step: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    torch.manual_seed(seed)
    with torch.no_grad():
        clean_feat = clip_embedding(clip_model, clean_01, device)

    # Start with small random perturbation inside [-eps, eps]
    delta = torch.empty_like(clean_01).uniform_(-eps, eps)
    delta = torch.clamp(clean_01 + delta, 0.0, 1.0) - clean_01
    delta.requires_grad_(True)

    for step in range(1, steps + 1):
        adv_01 = torch.clamp(clean_01 + delta, 0.0, 1.0)
        adv_feat = clip_embedding(clip_model, adv_01, device)

        # Untargeted drift: push embedding away from clean embedding
        drift_loss = F.cosine_similarity(adv_feat, clean_feat, dim=-1).mean()

        if lambda_lpips > 0.0:
            perceptual_loss = lpips_fn(
                clean_01 * 2.0 - 1.0, adv_01 * 2.0 - 1.0
            ).mean()
            total_loss = drift_loss + lambda_lpips * perceptual_loss
        else:
            total_loss = drift_loss

        total_loss.backward()

        with torch.no_grad():
            delta -= alpha * delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.copy_(torch.clamp(clean_01 + delta, 0.0, 1.0) - clean_01)
            delta.grad.zero_()

        if on_step is not None:
            on_step(step, steps)

    return torch.clamp(clean_01 + delta.detach(), 0.0, 1.0)


def protect_pil_image(
    pil_image: Image.Image,
    clip_model,
    lpips_fn,
    device: torch.device,
    eps: float = 0.020,
    alpha: float = 0.0010,
    steps: int = 60,
    lambda_lpips: float = 3.0,
    seed: int = 42,
    on_step: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Image.Image, dict]:
    preprocess_224 = transforms.Compose([
        transforms.Resize(
            (224, 224), interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
    ])

    clean_01 = preprocess_224(pil_image.convert("RGB")).unsqueeze(0).to(device)
    adv_01 = pgd_cloak(
        clean_01=clean_01,
        clip_model=clip_model,
        lpips_fn=lpips_fn,
        device=device,
        eps=eps,
        alpha=alpha,
        steps=steps,
        lambda_lpips=lambda_lpips,
        seed=seed,
        on_step=on_step,
    )

    metrics = compute_image_metrics(clean_01, adv_01, lpips_fn, clip_model, device)
    adv_pil = transforms.ToPILImage()(adv_01.squeeze(0).cpu())
    return adv_pil, metrics