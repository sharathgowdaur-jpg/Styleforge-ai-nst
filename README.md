<div align="center">

# 🎨 StyleForge AI — AdaIN Neural Style Transfer

**Turn any photo into a painting in seconds using Adaptive Instance Normalization (AdaIN).**

Built with **PyTorch** and **Flask**, featuring a sleek web UI, a REST API ready for **Render**, and a static frontend ready for **Vercel**.

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Flask-Web%20%26%20API-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
  <img src="https://img.shields.io/badge/Frontend-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white" alt="Vercel" />
  <img src="https://img.shields.io/badge/Backend-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Render" />
</p>

</div>

---

## ✨ Demo Results

| Content Image | Style Image | Stylized Output |
| :---: | :---: | :---: |
| <img src="Demo_IO_Images/i-p/i_p%20image.jpg" width="220" alt="Content Image" /> | <img src="Demo_IO_Images/i-p/style%201.png" width="220" alt="Style 1" /> | <img src="Demo_IO_Images/o-p/o_p%20style%201.jpg" width="220" alt="Output 1" /> |
| <img src="Demo_IO_Images/i-p/i_p%20image.jpg" width="220" alt="Content Image" /> | <img src="Demo_IO_Images/i-p/style%202.jpg" width="220" alt="Style 2" /> | <img src="Demo_IO_Images/o-p/o_p%20style%202.jpg" width="220" alt="Output 2" /> |

---

## 🚀 Key Features

- **Arbitrary Style Transfer** — Apply *any* painting or artistic style image without retraining for each style.
- **Adjustable Style Strength (`alpha`)** — Blend smoothly between the original content (`0.0`) and full stylization (`1.0`).
- **Pretrained & Ready to Run** — Includes normalized VGG encoder (`vgg_normalised.pth`) and trained AdaIN decoder (`decoder_final.pth`).
- **CPU & GPU Friendly** — Automatically uses CUDA when available and safely falls back to CPU (`map_location`).
- **Cloud-Ready Split Architecture** — Deploy the lightweight static frontend to **Vercel** and the PyTorch API to **Render**.
- **REST API Included** — `/health` check and `POST /api/transfer` endpoint returning base64 JPEG output.

---

## 🧠 How It Works

```mermaid
flowchart LR
    A["Vercel Static Frontend"] -->|"POST /api/transfer (content, style, alpha)"| B["Render Flask API"]
    B --> C["VGG-19 Encoder"]
    C --> D["AdaIN Feature Alignment"]
    D --> E["Trained Decoder Network"]
    E -->|"Stylized JPEG (base64)"| A
```

1. Both the **content** and **style** images are encoded into deep feature maps using a frozen VGG-19 encoder (`relu4_1`).
2. **AdaIN** aligns the mean and variance of the content features to match the style features.
3. The **alpha** slider controls the blend: `alpha * stylized + (1 - alpha) * content`.
4. The trained **decoder** reconstructs the final stylized image.

---

## 📁 Project Structure

```text
styleforge-ai-nst/
├── frontend/                   # Static frontend for Vercel
│   ├── index.html
│   └── config.js               # Set your Render backend URL here
├── NST_Code/
│   ├── app.py                  # Flask web app + REST API (/health, /api/transfer)
│   ├── train.py                # Training / fine-tuning script (CPU & GPU ready)
│   ├── utils/
│   │   ├── models.py           # VGGEncoder & Decoder architectures
│   │   └── utils.py            # ImageFolderDataset, transforms & AdaIN math
│   ├── templates/index.html    # Full local Flask UI
│   ├── examples/               # Sample images shown in the UI
│   ├── content_data/           # Small sample content images
│   ├── style_data/             # Small sample style images
│   ├── experiment/final_exp/   # Trained decoder_final.pth checkpoint
│   └── vgg_normalised.pth      # Pretrained VGG-19 encoder weights
├── Demo_IO_Images/             # README showcase inputs & outputs
├── Procfile                    # Render / Gunicorn start command
├── render.yaml                 # Render Blueprint configuration
├── vercel.json                 # Vercel static deployment configuration
├── requirements.txt            # CPU-friendly PyTorch & Flask dependencies
└── runtime.txt                 # Python 3.11.9 runtime pin
```

---

## ⚡ Quick Start (Run Locally)

### 1. Clone the repository
```bash
git clone https://github.com/sharathgowdaur-jpg/Styleforge-ai-nst.git
cd Styleforge-ai-nst
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Flask app
```bash
cd NST_Code
python app.py
```

Open **http://localhost:5000** in your browser, upload a **Content** image and a **Style** image, adjust **Style Strength**, and click **Transfer Style**.

---

## 🏋️ Training & Fine-Tuning

The training script automatically detects local dataset folders (`test2017/test2017` and `train_3`) or falls back to `NST_Code/content_data` and `NST_Code/style_data`.

```bash
cd NST_Code

# Quick CPU smoke test / fine-tune from existing decoder
python train.py \
  --resume \
  --decoder_path experiment/final_exp/decoder_final.pth \
  --epochs 1 \
  --max_iters 200 \
  --batch_size 2 \
  --experiment finetune_v1 \
  --save_interval 1

# Train with custom dataset paths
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
| `--max_iters` | `0` (full dataset) | Cap iterations per epoch (great for CPU runs) |
| `--batch_size` | `4` | Training batch size |
| `--epochs` | `1` | Number of training epochs |
| `--content_weight` | `1.0` | Content loss weight |
| `--style_weight` | `5` | Style loss weight |
| `--resume` | `False` | Resume or fine-tune from `--decoder_path` |

---

## 🔌 API Reference

### Health Check
```http
GET /health
```
**Response (`200 OK`):**
```json
{
  "status": "ok",
  "device": "cpu",
  "vgg_loaded": true,
  "decoder_loaded": true
}
```

### Transfer Style
```http
POST /api/transfer
Content-Type: multipart/form-data
```
| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `content` | File (`.jpg`, `.jpeg`, `.png`) | Yes | Content source image |
| `style` | File (`.jpg`, `.jpeg`, `.png`) | Yes | Style reference image |
| `alpha` | Float (`0.0` – `1.0`) | No | Style strength (default `1.0`) |

**Response (`200 OK`):**
```json
{
  "image": "data:image/jpeg;base64,...",
  "alpha": 0.8
}
```

---

## ☁️ Deployment Guide (Render + Vercel)

> **Why split hosting?** Vercel's serverless functions have a 250 MB bundle limit, which PyTorch + VGG weights exceed. Hosting the **API on Render** and the **UI on Vercel** keeps both fast, clean, and reliable.

### Step 1: Deploy Backend to Render
1. Push this repository to GitHub (make sure large datasets like `test2017/` and `train_3/` are **not** committed).
2. Go to [Render](https://render.com) → **New +** → **Blueprint** (or **Web Service**).
3. Connect your GitHub repo — Render will automatically detect `render.yaml` and `Procfile`.
4. Copy your deployed backend URL (e.g. `https://adain-style-transfer-api.onrender.com`).

**Optional Environment Variables:**
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ALLOWED_ORIGINS` | `*` | Restrict CORS to your Vercel domain |
| `MAX_IMAGE_SIZE` | `512` | Max input resize dimension (helps memory limits) |
| `VGG_PATH` | `NST_Code/vgg_normalised.pth` | Custom VGG weights path |
| `DECODER_PATH` | `NST_Code/experiment/final_exp/decoder_final.pth` | Custom decoder checkpoint path |

### Step 2: Deploy Frontend to Vercel
1. Open `frontend/config.js` and update your Render backend URL:
   ```js
   window.API_BASE_URL = "https://adain-style-transfer-api.onrender.com";
   ```
2. Commit and push the change to GitHub.
3. Go to [Vercel](https://vercel.com) → **Add New Project** → import your repo.
4. Deploy — `vercel.json` automatically serves the `frontend/` directory.

---

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, Torchvision (AdaIN + VGG-19 Encoder/Decoder)
- **Backend:** Flask, Gunicorn, Pillow, NumPy
- **Frontend:** HTML5, CSS3, Bootstrap 5, Vanilla JavaScript
- **Hosting:** Render (Backend API) & Vercel (Static Frontend)

---

## 📚 Reference

Based on **Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization** (Huang & Belongie, ICCV 2017).

---

<div align="center">

Made with ❤️ for AI-powered creativity. If you found this project helpful, consider giving it a ⭐!

</div>
