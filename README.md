# ImgSecure 🔍

**AI-Powered Image Forensics & Adversarial Immunization Toolkit**

ImgSecure adds subtle, imperceptible adversarial perturbations to images before they are shared online to disrupt visual feature extraction and unauthorized AI model usage. It pairs a forensic detection suite (**Phase 0**) with active PGD adversarial immunization (**Phase 1**) and an interactive Streamlit web app (`app.py`) backed by `immunize.py`.

---

## 🛡️ Why This Exists & Threat Model

Non-consensual image manipulation, unauthorized web scraping, and deepfakes pose critical threats to digital privacy and creative safety. ImgSecure bridges the gap between passive forensic detection and active defensive immunization—providing developers and creators the tools to audit and secure digital media.

### Threat Model
ImgSecure protects personal photos, diagrams, and visual assets against **unauthorized AI ingestion, automated visual indexing/retrieval, and style mimicry or generative manipulation** by third-party vision models.
- **Assumed Attacker & Boundary:** An adversary collects images posted online and feeds them into vision encoders or generative/editing pipelines to extract embeddings or synthesize altered media without consent. Perturbations are bounded within $\epsilon$ budgets on a surrogate vision encoder (CLIP `ViT-B/32`) to preserve human visual quality, and do not prevent non-AI manual edits, screenshots, or platform/access-control bypasses.

---

## 🧠 How It Works

Instead of altering an image's visible subject dramatically, ImgSecure nudges pixel values using **Projected Gradient Descent (PGD)** so vision models see a shifted embedding while human viewers see nearly the same image.
1. **Aspect-Preserving Prep (`224×224`):** Non-square images are resized while keeping aspect ratio and padded onto a `224×224` canvas (`resize_and_pad_224`) so subjects and diagrams are not stretched or squished[cite: 6].
2. **Iterative PGD Optimization:** Over a fixed number of steps, pixel updates stay within an $\epsilon$ budget (`Low`: `eps=0.015`, `Medium`: `eps=0.020`, `High`: `eps=0.030`) to push **CLIP (`ViT-B/32`)** embeddings away from the original representation.
3. **Perceptual Regularization:** In `Medium` (`lpips3.0_eps0.020_s60`), an **LPIPS** loss term (`lambda_lpips=3.0`) penalizes perceptual distortion to balance embedding drift and visual stealth.
4. **Threshold & UI Verification:** Outputs are checked against target thresholds—**CLIP Cosine Similarity (`< 0.75`)**, **PSNR (`> 35 dB`)**, **SSIM (`> 0.95`)**, and **LPIPS (`< 0.05`)**—with `PASS`/`FAIL` indicators and distinct per-preset PNG downloads in `app.py`[cite: 5].

---

## 🛠️ Phase 0: Image Forensics Suite

Phase 0 analyzes images for tampering and AI generation using three core computer vision techniques:

1. **Error Level Analysis (ELA):** Re-compresses images at known JPEG qualities to expose pixel-wise compression discrepancies. Tampered regions show up as high-error anomalies.
2. **Metadata Inspection:** Extracts raw EXIF data, surfacing hidden editing signatures, mismatched timestamps, or missing sensor tags.
3. **Noise Pattern Analysis:** Isolates high-frequency noise layers via Gaussian smoothing to reveal spatial inconsistencies caused by splicing or generative AI insertion.

---

## ⚡ Phase 1: Adversarial Immunization & Encoder Attacks

Phase 1 explores active defense by formulating **Latent Space Encoder Attacks** inspired by PhotoGuard. Instead of attacking a standard image classifier, ImgSecure targets the multimodal **CLIP (ViT-B/32)** vision-language encoder to induce semantic drift, breaking automated feature extraction while keeping perturbations visually imperceptible.

### Comparative Benchmark: FGSM vs. PGD on CLIP (ViT-B/32)
Both attacks were executed under an identical perturbation budget ($\epsilon = 0.03$) on the same test image:

| Attack Method | Final Cosine Similarity | PSNR (dB) | SSIM | Status / Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **FGSM** *(Single-Step)* | `0.8093` | `37.20` | `0.9925` | Moderate drift; single-step noise absorbed by transformer patch attention. |
| **PGD** *(Iterative, 30 Steps)* | `0.4980` | `38.14` | `0.9938` | **Success!** Robust semantic drift achieved below the $0.5$ threshold. |

- **Key Engineering Insight:** Iterative multi-step optimization (**PGD**) successfully warps Vision Transformer self-attention maps and collapses embedding similarity, whereas single-step gradient jumps (**FGSM**) lack the precision required for complex multimodal spaces. Both methods maintain an **SSIM > 0.99**, ensuring absolute visual stealth.

### Transformation Robustness Evaluation (`robustness_test.py`)

To test whether CLIP-space perturbations survive common sharing and editing pipelines, `adversarial_imgsecure.png` was evaluated against the clean reference image (`original_img.jpeg`) using cosine similarity on normalized `clip-vit-base-patch32` embeddings. Transformations pushing similarity **$\ge 0.75$** are flagged as **FAILED** (perturbation weakened enough that embeddings drift back toward the clean reference):

| Transformation | Cosine Similarity | Status |
| :--- | :---: | :--- |
| **Baseline (No Transform)** | `0.6619` | Protected |
| **Screenshot Sim (PNG)** | `0.6619` | Protected |
| **Brightness / Contrast (+5%)** | `0.6790` | Protected |
| **Gaussian Noise ($\sigma = 4$)** | `0.7005` | Protected |
| **JPEG Compression (Q=90)** | `0.7238` | Protected |
| **JPEG Compression (Q=75)** | `0.7568` | **Failed** ($\ge 0.75$) |
| **Resize 50% $\rightarrow$ 100%** | `0.7689` | **Failed** ($\ge 0.75$) |
| **JPEG Compression (Q=50)** | `0.8077` | **Failed** ($\ge 0.75$) |

### Quality Tuning & Candidate Trade-Offs (`quality_tuning.py` & `transform_check.py`)

To refine visual imperceptibility alongside semantic drift, PGD configurations were tuned across $\epsilon$, step count / step size ($\alpha$), and a perceptual loss weight ($\lambda_{\text{LPIPS}}$) in `total_loss = drift_loss + lambda_lpips * lpips_loss`, evaluated against target thresholds of **`PSNR > 35 dB`**, **`SSIM > 0.95`**, and **`LPIPS < 0.05`**, while keeping CLIP cosine similarity below **`0.75`**:

| Configuration | Clean `cos` | `PSNR` (dB) | `SSIM` | `LPIPS` | Targets Met | Trade-Off Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `base_eps0.030_s30` | `-0.1768` | `33.86` | `0.9043` | `0.1527` | `False` | Strong drift, misses all visual quality targets |
| `eps0.020_s30` | `-0.2379` | `36.91` | `0.9495` | `0.0756` | `False` | Strong negative `cos`; slightly short on `SSIM` and `LPIPS` |
| `eps0.015_s30` | `-0.1018` | `39.23` | `0.9693` | `0.0455` | `True` | First run to meet all visual targets via tighter $\epsilon$ (`0.015`) |
| `eps0.020_s60_a0.0010` | `0.0148` | `37.19` | `0.9528` | `0.0664` | `False` | Finer steps pass `SSIM > 0.95`; `LPIPS` stays above `0.05` |
| `eps0.020_s90_a0.0007` | `-0.0629` | `37.05` | `0.9514` | `0.0723` | `False` | Negative `cos` returns; `LPIPS` still above `0.05` |
| `lpips0.0_eps0.020_s60` | `0.0148` | `37.19` | `0.9528` | `0.0664` | `False` | Unregularized `eps=0.020, s60` reference |
| `lpips0.5_eps0.020_s60` | `0.0229` | `37.25` | `0.9536` | `0.0126` | `True` | `LPIPS` drops sharply with minimal shift in `cos` |
| `lpips1.5_eps0.020_s60` | `0.0513` | `37.36` | `0.9546` | `0.0061` | `True` | Very low `LPIPS`; clean `cos` rises to `0.0513` |
| `lpips3.0_eps0.020_s60` | `0.0189` | `37.53` | `0.9561` | `0.0040` | `True` | Best perceptual stealth in sweep (`LPIPS = 0.0040`) |

Three representative candidates were then validated across the transformation suite (`< 0.75` = protected):

| Transformation | `base_eps0.030_s30` | `eps0.015_s30` | `lpips3.0_eps0.020_s60` |
| :--- | :---: | :---: | :---: |
| `clean_adv` | `-0.2175` (Pass) | `-0.0891` (Pass) | `-0.0904` (Pass) |
| `png` | `-0.2175` (Pass) | `-0.0891` (Pass) | `-0.0904` (Pass) |
| `brightness_contrast` | `0.0091` (Pass) | `0.1650` (Pass) | `0.1931` (Pass) |
| `gaussian_noise` | `-0.0738` (Pass) | `0.1749` (Pass) | `0.4203` (Pass) |
| `jpeg_q90` | `0.1969` (Pass) | `0.3730` (Pass) | `0.3377` (Pass) |
| `jpeg_q75` | `0.4078` (Pass) | `0.5011` (Pass) | `0.6613` (Pass) |
| `jpeg_q50` | `0.6129` (Pass) | `0.7912` (**Fail**) | `0.8266` (**Fail**) |
| `resize_50_100` | `0.5299` (Pass) | `0.6618` (Pass) | `0.6427` (Pass) |

- **Final Choice Justification:** **`lpips3.0_eps0.020_s60`** is selected as the primary stealth-tuned configuration (`LPIPS = 0.0040`, `PSNR = 37.53 dB`, `SSIM = 0.9561`, passing 7/8 transforms) when minimizing visible distortion is priority one. **`eps0.015_s30`** (`PSNR = 39.23 dB`, `SSIM = 0.9693`, `LPIPS = 0.0455`) serves as a stronger unregularized fallback under noise (`0.1749` vs. `0.4203`) and compression (`0.5011` at `Q=75`, `0.7912` at `Q=50`), while `base_eps0.030_s30` passes all 8 transforms (`0.6129` at `Q=50`) at the cost of visible quality (`LPIPS = 0.1527`).

### Results & Sample UI Metrics
In addition to the benchmark sweeps above, UI tests on a dark-toned botanical photo highlight how presets behave on real photos:

| Run / Preset | CLIP Cosine Sim (`< 0.75`) | PSNR (`> 35 dB`) | SSIM (`> 0.95`) | LPIPS (`< 0.05`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **UI Medium (padded, `eps=0.020`, `s60`, `lpips=3.0`)**[cite: 5, 6] | `-0.1360` (Pass)[cite: 5] | `37.84 dB` (Pass)[cite: 5] | `0.9157` (Fail)[cite: 5] | `0.0074` (Pass)[cite: 5] | Aspect-preserved `224×224` padding; low LPIPS, `SSIM` below `0.95` on dark detail[cite: 5, 6]. |
| **UI High (unpadded, `eps=0.030`, `lpips=0.0`)**[cite: 3, 4] | `-0.1626` (Pass)[cite: 3] | `33.60 dB` (Fail)[cite: 3] | `0.8582` (Fail)[cite: 3] | `0.1769` (Fail)[cite: 3] | Strong CLIP drift, but visible grid/texture artifacts and misses PSNR/SSIM/LPIPS targets[cite: 3, 4]. |

- **Sample Images:** Place your UI screenshots (side-by-side comparison and metric badges) in `output/` or `assets/` and embed them here, e.g. `![UI Medium Result](assets/ui_medium_result.png)`.

---

## ⚠️ Limitations

Documenting boundary conditions clarifies where current Phase 1 protections hold and where stronger defenses are needed:

- **Aggressive JPEG Compression (`Q=50`) & Perceptual Regularization Trade-Off:** Both visual-target candidates fail at `jpeg_q50` (`0.7912` for `eps0.015_s30` and `0.8266` for `lpips3.0_eps0.020_s60`), and `lpips3.0_eps0.020_s60` shows higher drift than `eps0.015_s30` under Gaussian noise (`0.4203` vs. `0.1749`) and `jpeg_q75` (`0.6613` vs. `0.5011`) because perceptual constraints trade off some drift margin for visual stealth.
- **Spatial Resizing, Padding & Baseline Compression:** Resizing (`50% -> 100%`) and `Q=75` remain stress points on the baseline benchmark (`0.7689` and `0.7568`), while padding non-square images adds borders that slightly alter CLIP's input context and can show faint boundary texture at higher budgets[cite: 6].
- **Single-Encoder, Adaptive Attacks & Non-EoT Scope:** Perturbations are optimized against a single CLIP vision encoder (`clip-vit-base-patch32`) without Expectation over Transformation (EoT) training or adaptive attack/purification defenses, and quality tuning benchmarks were evaluated on a `224x224` reference image, so cross-model transferability and adaptive resilience remain ongoing targets.

---

## 📂 Project Structure

```text
IMGSECURE/
├── modules/
│   ├── ela.py              # Error Level Analysis 
│   ├── metadata.py         # EXIF metadata extraction 
│   └── noise.py            # Noise pattern analysis 
├── output/                 # Generated forensic, tuning, and adversarial artifacts
├── test_images/            # Sample images for testing
├── app.py                  # Interactive Streamlit dashboard for image protection
├── immunize.py             # Core PGD immunization & model loading helpers
├── analyze.py              # CLI entry point for forensics
├── encoder_attack.py       # PGD & FGSM CLIP encoder immunization pipeline
├── robustness_test.py           # Baseline transformation robustness evaluation
├── quality_tuning.py       # PGD + LPIPS quality vs. drift hyperparameter sweep
├── transform_check.py      # Post-transform validation for tuned candidates
├── resnet.py               # ResNet-50 batch inference & prediction plots
├── train.py                # Environment/GPU check & training scaffold
└── README.md

```

---

## 🚀 Setup & Installation

Clone the repository and install the required dependencies:

```bash
git clone [https://github.com/Kavyaa156/ImgSecure.git](https://github.com/Kavyaa156/ImgSecure.git)
cd ImgSecure
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install torch torchvision ftfy regex tqdm scikit-image pillow opencv-python numpy matplotlib lpips streamlit


```

*(Note: Ensure you install OpenAI's CLIP package directly from GitHub: `pip install git+https://github.com/openai/CLIP.git`)*

---

## 💻 Usage

### Launch Streamlit Web App

```bash
streamlit run app.py

```

### Run Forensic Analysis (Phase 0)

```bash
python analyze.py test_images/your_image.jpeg


```

### Run Adversarial Encoder Immunization Pipeline (Phase 1)

```bash
python encoder_attack.py


```

*(Outputs protected adversarial images and amplified noise maps to your workspace).*

### Run Transformation Robustness Suite

```bash
python robustness_test.py


```

### Run Quality Tuning & Candidate Transform Validation

```bash
python quality_tuning.py
python transform_check.py


```

---

## 📚 References

1. **Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014).** *Explaining and Harnessing Adversarial Examples*. arXiv:1412.6572.
2. **Salman, H., Khaddaj, A., Leclerc, G., Ilyas, A., & Madry, A. (2023).** *Raising the Cost of Malicious AI-Powered Image Editing* (PhotoGuard). Proceedings of the 40th International Conference on Machine Learning (ICML), PMLR 202.
3. **Shan, S., Cryan, J., Wenger, E., Zheng, H., Hanocka, R., & Zhao, B. Y. (2023).** *Glaze: Protecting Artists from Style Mimicry by Text-to-Image Models*. Proceedings of the 32nd USENIX Security Symposium.

---

## 🧰 Tech Stack

* **Deep Learning & Neural Networks:** PyTorch, torchvision, OpenAI CLIP (`ViT-B/32`), LPIPS perceptual metric, PyTorch Autograd & Computational Graphs
* **Computer Vision & Image Processing:** OpenCV (`cv2`), Pillow (`PIL`), NumPy, Scikit-Image (`skimage` for PSNR/SSIM structural metrics)
* **Adversarial Optimization & Security:** Projected Gradient Descent (PGD), Fast Gradient Sign Method (FGSM), perceptual loss regularization ($\lambda_{\text{LPIPS}}$), L₂-norm clipping, Epsilon-ball tensor projections
* **Image Forensics (Phase 0):** Error Level Analysis (ELA), EXIF metadata inspection, high-frequency spatial noise filtering via Gaussian blurring
* **Interactive UI & Tooling:** Streamlit, Requests, Matplotlib, Git / GitHub

---

## Author

**Kavyaa More** — Final-year B.E. Artificial Intelligence & Data Science

Building at the intersection of computer vision, deep learning security, and digital privacy.

[GitHub](https://github.com/Kavyaa156)