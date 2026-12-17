import io

from PIL import Image, ImageOps
import streamlit as st

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.immunize import get_device, load_models, protect_pil_image

st.set_page_config(page_title="ImgSecure", layout="wide")
st.title("ImgSecure — Adversarial Image Immunization")
st.caption("Upload → Protect → Download + Metrics")


@st.cache_resource
def get_pipeline():
    device = get_device()
    clip_model, lpips_fn = load_models(device)
    return clip_model, lpips_fn, device


def estimate_padding_color(pil_image: Image.Image) -> tuple[int, int, int]:
    """Sample edge pixels to choose a less jarring padding fill for non-square images."""
    rgb = pil_image.convert("RGB")
    w, h = rgb.size
    if w == 0 or h == 0:
        return (255, 255, 255)

    samples = []
    # Top and bottom rows
    for x in range(0, w, max(1, w // 32)):
        samples.append(rgb.getpixel((x, 0)))
        samples.append(rgb.getpixel((x, h - 1)))
    # Left and right columns
    for y in range(0, h, max(1, h // 32)):
        samples.append(rgb.getpixel((0, y)))
        samples.append(rgb.getpixel((w - 1, y)))

    avg_r = sum(p[0] for p in samples) // len(samples)
    avg_g = sum(p[1] for p in samples) // len(samples)
    avg_b = sum(p[2] for p in samples) // len(samples)
    return (avg_r, avg_g, avg_b)


def resize_and_pad_224(
    pil_image: Image.Image, fill: tuple[int, int, int] | None = None
) -> Image.Image:
    """Resize preserving aspect ratio and pad onto a 224x224 canvas."""
    rgb = pil_image.convert("RGB")
    pad_fill = fill if fill is not None else estimate_padding_color(rgb)
    fitted = ImageOps.contain(rgb, (224, 224), method=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (224, 224), color=pad_fill)
    offset_x = (224 - fitted.width) // 2
    offset_y = (224 - fitted.height) // 2
    canvas.paste(fitted, (offset_x, offset_y))
    return canvas


def metric_status(pass_cond: bool) -> str:
    return "PASS" if pass_cond else "FAIL"


uploaded_file = st.file_uploader(
    "Upload an image to protect",
    type=["png", "jpg", "jpeg"],
)

strength = st.slider(
    "Protection Strength",
    min_value=1,
    max_value=3,
    value=2,
    help="1 = Low (eps=0.015), 2 = Medium (eps=0.020, LPIPS-tuned), 3 = High (eps=0.030)",
)

preset_map = {
    1: {
        "slug": "low",
        "label": "Low (eps=0.015, Visual-Safe Fallback)",
        "eps": 0.015,
        "alpha": 0.0010,
        "steps": 30,
        "lambda_lpips": 0.0,
    },
    2: {
        "slug": "medium",
        "label": "Medium (eps=0.020, lpips3.0_eps0.020_s60)",
        "eps": 0.020,
        "alpha": 0.0010,
        "steps": 60,
        "lambda_lpips": 3.0,
    },
    3: {
        "slug": "high",
        "label": "High (eps=0.030, Strong Drift)",
        "eps": 0.030,
        "alpha": 0.0040,
        "steps": 30,
        "lambda_lpips": 0.0,
    },
}

cfg = preset_map[strength]
st.write(
    f"Selected: **{cfg['label']}** — `eps={cfg['eps']:.3f}`, "
    f"`alpha={cfg['alpha']:.4f}`, `steps={cfg['steps']}`, `lambda_lpips={cfg['lambda_lpips']:.1f}`"
)

file_token = (
    f"{uploaded_file.name}:{uploaded_file.size}" if uploaded_file is not None else None
)
current_signature = (file_token, strength)

if st.session_state.get("result_signature") != current_signature:
    st.session_state.pop("last_result", None)
    st.session_state["result_signature"] = current_signature

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert("RGB")
    padded_input = resize_and_pad_224(raw_image)

    st.image(
        padded_input,
        caption="Prepared Input (aspect-preserved & padded to 224×224)",
        width=320,
    )

    if st.button("Protect Image"):
        clip_model, lpips_fn, device = get_pipeline()
        progress_bar = st.progress(0, text="Starting PGD optimization...")

        def on_step(step: int, total: int):
            progress_bar.progress(
                int((step / total) * 100),
                text=f"Running PGD step {step}/{total} on {device}...",
            )

        with st.spinner("Optimizing adversarial cloak..."):
            adv_image, metrics = protect_pil_image(
                pil_image=padded_input,
                clip_model=clip_model,
                lpips_fn=lpips_fn,
                device=device,
                eps=cfg["eps"],
                alpha=cfg["alpha"],
                steps=cfg["steps"],
                lambda_lpips=cfg["lambda_lpips"],
                on_step=on_step,
            )

        progress_bar.empty()
        base_name = uploaded_file.name.rsplit(".", 1)[0]
        st.session_state["last_result"] = {
            "orig_224": padded_input,
            "adv_image": adv_image,
            "metrics": metrics,
            "label": cfg["label"],
            "download_name": f"{base_name}_imgsecure_{cfg['slug']}_protected.png",
        }

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        metrics = res["metrics"]

        col1, col2 = st.columns(2)
        with col1:
            st.image(res["orig_224"], caption="Original (224×224 padded)", width="stretch")
        with col2:
            st.image(
                res["adv_image"],
                caption=f"Protected ({res['label']})",
                width="stretch",
            )

        cos_ok = metrics["cosine_sim"] < 0.75
        psnr_ok = metrics["psnr_db"] > 35.0
        ssim_ok = metrics["ssim"] > 0.95
        lpips_ok = metrics["lpips"] < 0.05

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "CLIP Cosine Sim (< 0.75)",
            f"{metrics['cosine_sim']:.4f}",
            delta=metric_status(cos_ok),
            delta_color="normal" if cos_ok else "inverse",
        )
        m2.metric(
            "PSNR (> 35 dB)",
            f"{metrics['psnr_db']:.2f} dB",
            delta=metric_status(psnr_ok),
            delta_color="normal" if psnr_ok else "inverse",
        )
        m3.metric(
            "SSIM (> 0.95)",
            f"{metrics['ssim']:.4f}",
            delta=metric_status(ssim_ok),
            delta_color="normal" if ssim_ok else "inverse",
        )
        m4.metric(
            "LPIPS (< 0.05)",
            f"{metrics['lpips']:.4f}",
            delta=metric_status(lpips_ok),
            delta_color="normal" if lpips_ok else "inverse",
        )

        png_buf = io.BytesIO()
        res["adv_image"].save(png_buf, format="PNG")
        st.download_button(
            label="Download Protected Image (PNG)",
            data=png_buf.getvalue(),
            file_name=res["download_name"],
            mime="image/png",
        )
    else:
        st.info("Click **Protect Image** to run immunization for the current image and strength setting.")