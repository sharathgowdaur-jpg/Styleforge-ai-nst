<div align="center">

<!-- Animated Gradient Wave Banner -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:6366f1,50:a855f7,100:ec4899&height=200&section=header&text=StyleForge%20AI&fontSize=64&fontColor=ffffff&fontAlignY=38&animation=fadeIn&desc=AdaIN%20Neural%20Style%20Transfer&descAlignY=62&descSize=22" width="100%" alt="StyleForge AI Banner" />

<!-- Logo -->
<img src="frontend/logo.png" width="128" alt="StyleForge AI Logo" />

<br />

<!-- Animated Typing Subtitle -->
<a href="https://styleforge-ai-nst.vercel.app">
  <img src="https://readme-typing-svg.demolab.com?font=Orbitron&weight=600&size=20&duration=3000&pause=1000&color=C084FC&center=true&vCenter=true&width=640&lines=Transform+any+photo+into+art+in+seconds!;Powered+by+PyTorch+AdaIN+%26+VGG-19;Live+on+Vercel+%2B+Render+Cloud" alt="Typing SVG" />
</a>

<br /><br />

<!-- Live Production Links -->
<p>
  <a href="https://styleforge-ai-nst.vercel.app">
    <img src="https://img.shields.io/badge/LIVE%20APP-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=00D8FF" alt="Live App on Vercel" />
  </a>
  <a href="https://styleforge-ai-nst.onrender.com">
    <img src="https://img.shields.io/badge/LIVE%20API-Render-46E3B7?style=for-the-badge&logo=render&logoColor=0f172a" alt="Live API on Render" />
  </a>
  <a href="https://styleforge-ai-nst.onrender.com/health">
    <img src="https://img.shields.io/badge/STATUS-Health%20Check-10B981?style=for-the-badge&logo=statuspage&logoColor=white" alt="API Health Check" />
  </a>
</p>

<!-- Tech Stack Badges -->
<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Flask-REST%20API-A855F7?style=flat-square&logo=flask&logoColor=white" alt="Flask" />
  <img src="https://img.shields.io/badge/Bootstrap-5.3-7952B3?style=flat-square&logo=bootstrap&logoColor=white" alt="Bootstrap" />
  <img src="https://img.shields.io/badge/Gunicorn-WSGI-499848?style=flat-square&logo=gunicorn&logoColor=white" alt="Gunicorn" />
</p>

</div>

---

## 🌐 Live Production Links

| Service | Platform | URL | Purpose |
| :--- | :---: | :--- | :--- |
| **Web App** | ![Vercel](https://img.shields.io/badge/-Vercel-000000?style=flat-square&logo=vercel) | [**styleforge-ai-nst.vercel.app**](https://styleforge-ai-nst.vercel.app) | Upload content/style images & adjust style strength |
| **Backend API** | ![Render](https://img.shields.io/badge/-Render-46E3B7?style=flat-square&logo=render&logoColor=black) | [**styleforge-ai-nst.onrender.com**](https://styleforge-ai-nst.onrender.com) | PyTorch AdaIN inference engine & Flask UI |
| **Health Check** | ![OK](https://img.shields.io/badge/-GET%20%2Fhealth-10B981?style=flat-square) | [**`/health`**](https://styleforge-ai-nst.onrender.com/health) | Confirms VGG & decoder models are loaded |

> 💡 **Note:** Render's free tier may take ~30–50 seconds to wake up on the very first request after being idle.

---

## 🎨 Showcase Results

<div align="center">

| Content Image | Style Reference | Stylized Output |
| :---: | :---: | :---: |
| <img src="Demo_IO_Images/i-p/i_p%20image.jpg" width="230" alt="Content Image" /> | <img src="Demo_IO_Images/i-p/style%201.png" width="230" alt="Style 1" /> | <img src="Demo_IO_Images/o-p/o_p%20style%201.jpg" width="230" alt="Output 1" /> |
| <img src="Demo_IO_Images/i-p/i_p%20image.jpg" width="230" alt="Content Image" /> | <img src="Demo_IO_Images/i-p/style%202.jpg" width="230" alt="Style 2" /> | <img src="Demo_IO_Images/o-p/o_p%20style%202.jpg" width="230" alt="Output 2" /> |

</div>

---

## ✨ Features

- **🎭 Arbitrary Style Transfer** — Apply *any* painting or artistic texture without retraining per style.
- **🎚️ Smooth Style Strength (`alpha`)** — Blend seamlessly from original photo (`0.0`) to full artistic style (`1.0`).
- **⚡ Pretrained & Ready** — Ships with normalized VGG-19 encoder (`vgg_normalised.pth`) and trained AdaIN decoder (`decoder_final.pth`).
- **🖥️ CPU & GPU Compatible** — Auto-detects CUDA and safely falls back to CPU (`map_location`, `weights_only=False` for PyTorch 2.6+).
- **☁️ Split Cloud Architecture** — Fast static frontend on **Vercel** + PyTorch inference API on **Render**.
- **🔌 REST API Included** — Simple `POST /api/transfer` endpoint returning base64 JPEG output.

---

## 🧠 How It Works

```mermaid
flowchart LR
    A["🎨 Vercel Frontend"] -->|"POST /api/transfer"| B["⚙️ Render Flask API"]
    B --> C["VGG-19 Encoder"]
    C --> D["AdaIN Feature Alignment"]
    D --> E["Trained Decoder"]
    E -->|"Stylized JPEG (base64)"| A
```

1. **Encode** — Content and style images are passed through a frozen VGG-19 encoder up to `relu4_1`.
2. **Align** — **AdaIN** transfers the channel-wise mean and standard deviation of the style features onto the content features.
3. **Blend** — The `alpha` slider interpolates: `alpha × stylized + (1 - alpha) × content`.
4. **Decode** — The trained decoder reconstructs the final stylized image.

---

## 📁 Project Structure

```text
Styleforge-ai-nst/
├── frontend/                   # Static Vercel frontend
│   ├── index.html              # Responsive dark UI + logo & favicons
│   ├── config.js               # Live Render API base URL
│   ├── vercel.json             # Static routing config
│   ├── logo.png                # 512×512 transparent logo
│   ├── favicon.png             # 64×64 favicon
│   └── favicon.ico             # Multi-size favicon
├── NST_Code/
│   ├── app.py                  # Flask server + REST API (/health, /api/transfer)
│   ├── train.py                # Training & fine-tuning script (CPU/GPU ready)
│   ├── utils/
│   │   ├── models.py           # VGGEncoder & Decoder networks
│   │   └── utils.py            # Dataset, transforms & AdaIN math
│   ├── static/                 # Logo, favicons & uploads/.gitkeep
│   ├── templates/index.html    # Full Flask web UI
│   ├── examples/               # Sample inputs & outputs
│   ├── content_data/           # Sample content images
│   ├── style_data/             # Sample style images
│   ├── experiment/final_exp/   # Trained decoder_final.pth checkpoint
│   └── vgg_normalised.pth      # Pretrained VGG-19 weights
├── Demo_IO_Images/             # Showcase images for README
├── Procfile                    # Gunicorn start command
├── render.yaml                 # Render Blueprint configuration
├── vercel.json                 # Root Vercel config
├── requirements.txt            # CPU-friendly Python dependencies
├── runtime.txt                 # Python 3.11.9 runtime pin
├── .vercelignore               # Excludes heavy ML files from Vercel
└── .gitignore                  # Keeps datasets, uploads & secrets private
```

---

## ⚡ Quick Start (Run Locally)

```bash
# 1. Clone the repository
git clone https://github.com/sharathgowdaur-jpg/Styleforge-ai-nst.git
cd Styleforge-ai-nst

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the Flask server
cd NST_Code
python app.py
```

Open **http://localhost:5000** in your browser.

---

## 🏋️ Training & Fine-Tuning

```bash
cd NST_Code

# Fine-tune from the existing decoder (capped iterations for CPU)
python train.py \
  --resume \
  --decoder_path experiment/final_exp/decoder_final.pth \
  --epochs 1 \
  --max_iters 200 \
  --batch_size 2 \
  --experiment finetune_v1 \
  --save_interval 1

# Train with custom datasets
python train.py \
  --content_dir /path/to/content_images \
  --style_dir /path/to/style_images \
  --epochs 5 \
  --batch_size 8 \
  --experiment my_exp
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--content_dir` | Auto-detected | Path to content image folder |
| `--style_dir` | Auto-detected | Path to style image folder |
| `--vgg` | `NST_Code/vgg_normalised.pth` | Path to pretrained VGG weights |
| `--max_iters` | `0` (full dataset) | Limit iterations per epoch (ideal for CPU) |
| `--batch_size` | `4` | Training batch size |
| `--epochs` | `1` | Number of epochs |
| `--content_weight` | `1.0` | Content loss weight |
| `--style_weight` | `5` | Style loss weight |
| `--resume` | `False` | Resume/fine-tune from `--decoder_path` |

---

## 🔌 API Reference

### `GET /health`
Returns server status and confirms model weights are loaded.
```json
{
  "status": "ok",
  "device": "cpu",
  "vgg_loaded": true,
  "decoder_loaded": true
}
```

### `POST /api/transfer`
Send `multipart/form-data`:

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `content` | Image (`.jpg`, `.jpeg`, `.png`) | Yes | Content source photo |
| `style` | Image (`.jpg`, `.jpeg`, `.png`) | Yes | Style reference artwork |
| `alpha` | Float (`0.0` – `1.0`) | No | Style strength (default `1.0`) |

**Response (`200 OK`):**
```json
{
  "image": "data:image/jpeg;base64,...",
  "alpha": 0.8
}
```

---

## 📚 Reference

Based on **Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization** (*Huang & Belongie, ICCV 2017*).

---

<div align="center">

<!-- Animated Footer Wave -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:ec4899,50:a855f7,100:6366f1&height=120&section=footer&text=Star%20this%20repo%20if%20you%20like%20it!%20%E2%AD%90&fontSize=18&fontColor=ffffff&fontAlignY=70&animation=twinkling" width="100%" alt="Footer Wave" />

</div>
