import csv
from io import BytesIO
from pathlib import Path

import clip
from PIL import Image, ImageEnhance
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


@torch.no_grad()
def get_clip_embedding(model, img_01: torch.Tensor, device: torch.device) -> torch.Tensor:
    feat = model.encode_image(normalize_for_clip(img_01, device))
    return F.normalize(feat.float(), dim=-1)


def apply_transform(img_01: torch.Tensor, transform_name: str, device: torch.device, seed: int = 42) -> torch.Tensor:
    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()
    pil = to_pil(img_01.squeeze(0).detach().cpu())

    if transform_name == "clean_adv":
        return img_01.clone()

    if transform_name == "png":
        buf = BytesIO()
        pil.save(buf, format="PNG")
        buf.seek(0)
        out = to_tensor(Image.open(buf).convert("RGB"))

    elif transform_name == "brightness_contrast":
        out_pil = ImageEnhance.Brightness(pil).enhance(1.15)
        out_pil = ImageEnhance.Contrast(out_pil).enhance(1.15)
        out = to_tensor(out_pil)

    elif transform_name == "gaussian_noise":
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(img_01.shape, generator=gen) * 0.02
        out = torch.clamp(img_01.detach().cpu() + noise, 0.0, 1.0).squeeze(0)

    elif transform_name.startswith("jpeg_q"):
        q = int(transform_name.replace("jpeg_q", ""))
        buf = BytesIO()
        pil.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = to_tensor(Image.open(buf).convert("RGB"))

    elif transform_name == "resize_50_100":
        h, w = pil.height, pil.width
        down = pil.resize((max(1, w // 2), max(1, h // 2)), resample=Image.Resampling.BILINEAR)
        up = down.resize((w, h), resample=Image.Resampling.BILINEAR)
        out = to_tensor(up)

    else:
        raise ValueError(f"Unknown transform: {transform_name}")

    return out.unsqueeze(0).to(device)


def main():
    clean_path = Path("test_images/original_img.jpeg")  
    adv_dir = Path("output/quality_tuning")
    out_csv = adv_dir / "transform_robustness_candidates.csv"

    candidates = [
        "base_eps0.030_s30.png",
        "eps0.015_s30.png",
        "lpips3.0_eps0.020_s60.png",
    ]

    transforms_list = [
        "clean_adv",
        "png",
        "brightness_contrast",
        "gaussian_noise",
        "jpeg_q90",
        "jpeg_q75",
        "jpeg_q50",
        "resize_50_100",
    ]

    device = get_device()
    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_model.eval()

    preprocess_224 = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    clean_01 = preprocess_224(Image.open(clean_path).convert("RGB")).unsqueeze(0).to(device)
    e_clean = get_clip_embedding(clip_model, clean_01, device)

    rows = []
    for fname in candidates:
        adv_path = adv_dir / fname
        if not adv_path.exists():
            print(f"Skipping missing file: {adv_path}")
            continue

        adv_01 = preprocess_224(Image.open(adv_path).convert("RGB")).unsqueeze(0).to(device)
        print(f"\n=== Candidate: {fname} ===")

        for t_name in transforms_list:
            t_adv_01 = apply_transform(adv_01, t_name, device)
            e_t_adv = get_clip_embedding(clip_model, t_adv_01, device)
            cos_val = float(F.cosine_similarity(e_clean, e_t_adv, dim=-1).item())
            passed = cos_val < 0.75

            row = {
                "candidate": fname,
                "transform": t_name,
                "cos_clean_vs_t_adv": round(cos_val, 4),
                "pass_lt_0.75": passed,
            }
            rows.append(row)
            print(f"  {t_name:20s} | cos={row['cos_clean_vs_t_adv']:7.4f} | <0.75: {passed}")

    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved transformation table to {out_csv}")


if __name__ == "__main__":
    main()