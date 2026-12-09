import csv
from pathlib import Path

import clip
import lpips
import numpy as np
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


def normalize_for_clip(img_01: torch.Tensor, device: torch.device) -> torch.Tensor:
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    return (img_01 - mean) / std


def clip_embedding(model, img_01: torch.Tensor, device: torch.device, normalize: bool = True) -> torch.Tensor:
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
        lpips_val = float(lpips_fn(clean_01 * 2.0 - 1.0, adv_01 * 2.0 - 1.0).item())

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
) -> torch.Tensor:
    torch.manual_seed(seed)
    with torch.no_grad():
        clean_feat = clip_embedding(clip_model, clean_01, device)

    # Start with small random perturbation inside [-eps, eps]
    delta = torch.empty_like(clean_01).uniform_(-eps, eps)
    delta = torch.clamp(clean_01 + delta, 0.0, 1.0) - clean_01
    delta.requires_grad_(True)

    for _ in range(steps):
        adv_01 = torch.clamp(clean_01 + delta, 0.0, 1.0)
        adv_feat = clip_embedding(clip_model, adv_01, device)

        # Untargeted drift: push embedding away from clean embedding
        # Minimize cosine similarity (equivalent to maximizing 1 - cos_sim)
        drift_loss = F.cosine_similarity(adv_feat, clean_feat, dim=-1).mean()

        if lambda_lpips > 0.0:
            perceptual_loss = lpips_fn(clean_01 * 2.0 - 1.0, adv_01 * 2.0 - 1.0).mean()
            total_loss = drift_loss + lambda_lpips * perceptual_loss
        else:
            total_loss = drift_loss

        total_loss.backward()

        with torch.no_grad():
            # Gradient descent on drift_loss decreases cosine similarity
            delta -= alpha * delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.copy_(torch.clamp(clean_01 + delta, 0.0, 1.0) - clean_01)
            delta.grad.zero_()

    return torch.clamp(clean_01 + delta.detach(), 0.0, 1.0)


def main():
    image_path = Path("test_images/original_img.jpeg")  # Update to your test image path
    out_dir = Path("output/quality_tuning")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Running on device: {device}")

    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad_(False)

    # 'alex' is fast on CPU and well-suited for iterative loops
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    preprocess_224 = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    pil_img = Image.open(image_path).convert("RGB")
    clean_01 = preprocess_224(pil_img).unsqueeze(0).to(device)

    configs = [
        {"name": "lpips0.0_eps0.020_s60", "eps": 0.020, "alpha": 0.0010, "steps": 60, "lambda_lpips": 0.0},
        {"name": "lpips0.5_eps0.020_s60", "eps": 0.020, "alpha": 0.0010, "steps": 60, "lambda_lpips": 0.5},
        {"name": "lpips1.5_eps0.020_s60", "eps": 0.020, "alpha": 0.0010, "steps": 60, "lambda_lpips": 1.5},
        {"name": "lpips3.0_eps0.020_s60", "eps": 0.020, "alpha": 0.0010, "steps": 60, "lambda_lpips": 3.0},
    ]

    results = []
    for cfg in configs:
        adv_01 = pgd_cloak(
            clean_01=clean_01,
            clip_model=clip_model,
            lpips_fn=lpips_fn,
            device=device,
            eps=cfg["eps"],
            alpha=cfg["alpha"],
            steps=cfg["steps"],
            lambda_lpips=cfg["lambda_lpips"],
        )

        metrics = compute_image_metrics(clean_01, adv_01, lpips_fn, clip_model, device)
        meets_targets = (
            metrics["psnr_db"] > 35.0
            and metrics["ssim"] > 0.95
            and metrics["lpips"] < 0.05
        )

        row = {
            "name": cfg["name"],
            "eps": cfg["eps"],
            "steps": cfg["steps"],
            "alpha": cfg["alpha"],
            "lambda_lpips": cfg["lambda_lpips"],
            "cosine_sim": round(metrics["cosine_sim"], 4),
            "psnr_db": round(metrics["psnr_db"], 2),
            "ssim": round(metrics["ssim"], 4),
            "lpips": round(metrics["lpips"], 4),
            "meets_all_targets": meets_targets,
        }
        results.append(row)

        adv_pil = transforms.ToPILImage()(adv_01.squeeze(0).cpu())
        adv_pil.save(out_dir / f"{cfg['name']}.png")

        print(
            f"{row['name']:26s} | cos={row['cosine_sim']:.4f} | "
            f"PSNR={row['psnr_db']:.2f} | SSIM={row['ssim']:.4f} | "
            f"LPIPS={row['lpips']:.4f} | targets={row['meets_all_targets']}"
        )

    csv_path = out_dir / "quality_tuning_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results to {csv_path}")


if __name__ == "__main__":
    main()