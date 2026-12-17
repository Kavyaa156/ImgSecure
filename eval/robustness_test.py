import io
import os
import requests
import urllib3
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from transformers import CLIPModel, CLIPProcessor

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------
# 1. Configuration & Paths
# ---------------------------------------------------------
CLEAN_IMAGE_URL = "https://images.cocodataset.org/test-stuff2017/000000028352.jpg"
ADV_IMAGE_PATH = "adversarial_imgsecure.png"
MODEL_ID = "openai/clip-vit-base-patch32"

# Cosine similarity threshold:
# Above this value means the transformed image drifted back close to the original embedding
FAILURE_THRESHOLD = 0.75

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running robustness evaluation on: {device}")

model = CLIPModel.from_pretrained(MODEL_ID).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model.eval()


# ---------------------------------------------------------
# 2. CLIP Embedding Extraction
# ---------------------------------------------------------
@torch.no_grad()
def get_clip_embedding(pil_img: Image.Image) -> torch.Tensor:
    inputs = processor(images=pil_img, return_tensors="pt").to(device)
    vision_out = model.vision_model(pixel_values=inputs["pixel_values"])
    embeds = model.visual_projection(vision_out.pooler_output)
    return F.normalize(embeds, p=2, dim=-1)


# ---------------------------------------------------------
# 3. Transformation Suite
# ---------------------------------------------------------
def apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def apply_resize_roundtrip(img: Image.Image, scale: float = 0.5) -> Image.Image:
    w, h = img.size
    downsampled = img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
    return downsampled.resize((w, h), Image.Resampling.BILINEAR)


def apply_gaussian_noise(img: Image.Image, sigma: float = 4.0) -> Image.Image:
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0.0, sigma, arr.shape)
    noisy_arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_arr)


def apply_brightness_contrast(
    img: Image.Image, brightness: float = 1.05, contrast: float = 1.05
) -> Image.Image:
    out = ImageEnhance.Brightness(img).enhance(brightness)
    out = ImageEnhance.Contrast(out).enhance(contrast)
    return out


def apply_screenshot_sim(img: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="PNG")
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


# ---------------------------------------------------------
# 4. Evaluation Pipeline
# ---------------------------------------------------------
def run_robustness_suite():
    if not os.path.exists(ADV_IMAGE_PATH):
        raise FileNotFoundError(
            f"Could not find '{ADV_IMAGE_PATH}'. Check the output filename in encoder_attack.py."
        )

    print("Fetching clean reference image from COCO URL...")
    with requests.get(CLEAN_IMAGE_URL, stream=True, verify=False) as resp:
        resp.raise_for_status()
        clean_img = Image.open(resp.raw).convert("RGB")

    adv_img = Image.open(ADV_IMAGE_PATH).convert("RGB")

    clean_emb = get_clip_embedding(clean_img)
    base_adv_emb = get_clip_embedding(adv_img)
    baseline_sim = torch.sum(clean_emb * base_adv_emb).item()

    transformations = {
        "Baseline (No Transform)": adv_img,
        "JPEG Compression (Q=90)": apply_jpeg(adv_img, 90),
        "JPEG Compression (Q=75)": apply_jpeg(adv_img, 75),
        "JPEG Compression (Q=50)": apply_jpeg(adv_img, 50),
        "Resize 50% -> 100%": apply_resize_roundtrip(adv_img, 0.5),
        "Gaussian Noise (sigma=4)": apply_gaussian_noise(adv_img, sigma=4.0),
        "Brightness/Contrast (+5%)": apply_brightness_contrast(adv_img, 1.05, 1.05),
        "Screenshot Sim (PNG)": apply_screenshot_sim(adv_img),
    }

    print("\n" + "=" * 72)
    print(f"{'Transformation':<28} | {'Cosine Sim':<12} | {'Status'}")
    print("=" * 72)

    for name, transformed_img in transformations.items():
        trans_emb = get_clip_embedding(transformed_img)
        sim = torch.sum(clean_emb * trans_emb).item()

        status = (
            "FAILED (Similarity High)"
            if sim >= FAILURE_THRESHOLD
            else "PROTECTED"
        )
        print(f"{name:<28} | {sim:<12.4f} | {status}")

    print("=" * 72)
    print(f"Baseline Adversarial Similarity: {baseline_sim:.4f}")
    print(f"Failure Threshold: >= {FAILURE_THRESHOLD:.2f}")


if __name__ == "__main__":
    run_robustness_suite()