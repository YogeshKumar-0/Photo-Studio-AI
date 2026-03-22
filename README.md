# 📷 Photo Studio AI Agent

Automates the full photo studio workflow:
1. **Remove background** — AI-powered (rembg, runs 100% locally)
2. **Apply custom background color** — any hex color
3. **Enhance** — brightness, contrast, sharpness
4. **Generate print sheet** — 4–16 copies tiled on A4 at 300 DPI

---

## 🗂 Project Structure

```
photo-studio-agent/
├── backend/
│   └── main.py          ← FastAPI server (Python)
├── frontend/
│   └── index.html       ← UI (open in any browser)
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### 1. Install Python dependencies

```bash
cd photo-studio-agent
pip install -r requirements.txt
```

> **First run**: `rembg` will automatically download the AI model (~170 MB).
> This only happens once and is cached locally.

### 2. Start the backend

```bash
cd backend
python main.py
```

The API will be available at `http://localhost:8000`.
You can check it's running at: `http://localhost:8000/health`

### 3. Open the frontend

Simply open `frontend/index.html` in your browser.
No build step, no Node.js, no install — just open the file.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check server status |
| POST | `/process` | Full pipeline → returns print sheet |
| POST | `/preview` | Quick preview (single photo, low-res) |

### POST `/process` — Form parameters

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | File | required | Input photo |
| `bg_color` | string | `#ffffff` | Background hex color |
| `copies` | int | `8` | Number of copies on sheet |
| `photo_width_mm` | float | `35` | Photo width in mm |
| `photo_height_mm` | float | `45` | Photo height in mm |
| `dpi` | int | `300` | Output DPI (150/300/600) |
| `brightness` | float | `1.05` | Brightness multiplier |
| `contrast` | float | `1.15` | Contrast multiplier |
| `sharpness` | float | `1.30` | Sharpness multiplier |
| `output_format` | string | `PNG` | `PNG` or `PDF` |

---

## 🖥 System Requirements

- Python 3.9+
- ~500 MB disk space (for the AI model)
- Any OS: Windows, macOS, Linux

### GPU acceleration (optional)

If you have an NVIDIA GPU, install:
```bash
pip install rembg[gpu] onnxruntime-gpu
```
This speeds up background removal significantly.

### CPU-only

Works perfectly on CPU. Background removal takes ~2–5 seconds per photo.

---

## 📸 Supported Quick Size Presets

| Preset | Size |
|--------|------|
| Passport | 35 × 45 mm |
| US Visa | 51 × 51 mm |
| ID Card | 40 × 60 mm |
| 4×6 cm | 40 × 60 mm |

---

## 🔧 Customisation

**Add more AI models** — edit `main.py` line with `new_session(...)`:
- `u2net` — general purpose
- `u2net_human_seg` — optimized for people (default)
- `isnet-general-use` — higher quality, slower
- `silueta` — fast, good for portraits

**Change sheet paper size** — edit `generate_sheet()` in `main.py`:
```python
sheet_width_mm=210.0,   # A4 default
sheet_height_mm=297.0,
```

---

## 🧩 How It Works

```
Upload → rembg AI removes BG → apply hex BG → Pillow enhances →
resize to target dimensions → tile N copies → save A4 @ 300 DPI
```

The AI model (`u2net_human_seg`) is a neural network trained specifically
for human portrait segmentation — same technology used in professional
photo editing tools.
