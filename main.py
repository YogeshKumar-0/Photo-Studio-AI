import io
import math
import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from rembg import remove, new_session
from PIL import Image, ImageEnhance
import uvicorn

app = FastAPI(title="Photo Studio AI Agent", version="18.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

rembg_session = new_session("isnet-general-use")
face_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

PRESETS = {
    "passport_india":      {"w": 35,  "h": 45},
    "pan_card":            {"w": 25,  "h": 35},
    "aadhar_card":         {"w": 35,  "h": 45},
    "driving_license_in":  {"w": 35,  "h": 45},
    "voter_id":            {"w": 25,  "h": 32},
    "ration_card":         {"w": 25,  "h": 35},
    "railway_pass":        {"w": 25,  "h": 30},
    "stamp_size":          {"w": 25,  "h": 30},
    "visa_schengen":       {"w": 35,  "h": 45},
    "visa_uk":             {"w": 35,  "h": 45},
    "visa_canada":         {"w": 50,  "h": 70},
    "visa_australia":      {"w": 35,  "h": 45},
    "visa_uae":            {"w": 43,  "h": 55},
    "visa_china":          {"w": 33,  "h": 48},
    "passport_us":         {"w": 51,  "h": 51},
    "passport_uk":         {"w": 35,  "h": 45},
    "passport_canada":     {"w": 50,  "h": 70},
    "passport_australia":  {"w": 35,  "h": 45},
    "passport_uae":        {"w": 43,  "h": 55},
    "id_card":             {"w": 25,  "h": 35},
    "company_id":          {"w": 30,  "h": 40},
    "school_id":           {"w": 25,  "h": 35},
    "atm_photo":           {"w": 28,  "h": 35},
    "custom":              {"w": 35,  "h": 45},
}

# ICAO calibrated constants
HEAD_FILL  = 0.58   # head (crown→chin) / frame_height
TOP_FILL   = 0.08   # clearance above crown / frame_height
CROWN_FRAC = 0.16   # crown above face-bbox top / face-bbox height

def fix_exif_rotation(image):
    try:
        exif = image._getexif()
        if exif:
            rotations = {3: 180, 6: 270, 8: 90}
            orientation = exif.get(274)
            if orientation in rotations:
                image = image.rotate(rotations[orientation], expand=True)
    except Exception:
        pass
    return image

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)
    return (int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16))

def remove_background(image):
    w, h = image.size
    scale = 1
    if max(w, h) < 1200:
        scale = 2
        image = image.resize((w * scale, h * scale), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    result = Image.open(io.BytesIO(remove(buf.getvalue(), session=rembg_session))).convert("RGBA")
    r, g, b, a = result.split()
    a_arr = np.array(a, dtype=np.uint8)
    a_arr[a_arr < 30] = 0
    a_s = cv2.GaussianBlur(a_arr, (3, 3), 0.8)
    a_s[a_arr > 220] = 255
    a_s[a_arr == 0] = 0
    result = Image.merge("RGBA", (r, g, b, Image.fromarray(a_s)))
    if scale > 1:
        result = result.resize((w, h), Image.LANCZOS)
    return result

def run_cascade(gray_img):
    """Run all cascades and return largest face found."""
    best, best_area = None, 0
    for cascade in [face_cascade, profile_cascade]:
        for min_s in [(20, 20), (30, 30), (40, 40)]:
            for neigh in [1, 2, 3]:
                try:
                    faces = cascade.detectMultiScale(
                        gray_img, scaleFactor=1.05,
                        minNeighbors=neigh, minSize=min_s,
                        flags=cv2.CASCADE_SCALE_IMAGE)
                    if len(faces) > 0:
                        face = max(faces, key=lambda f: f[2] * f[3])
                        area = face[2] * face[3]
                        if area > best_area:
                            best_area = area
                            best = face
                except Exception:
                    pass
    return best


def detect_face_fullimage(rgb_arr, subj_top=None, subj_bottom=None, subj_left=None, subj_right=None):
    """
    Two-pass face detection strategy:

    Pass 1 — Head zone crop + 4x upscale:
      Crop to top 38% of subject height (head zone).
      Also crop horizontally to subject width.
      Upscale this small region by 4x — makes tiny faces in full-body
      shots large enough for reliable detection.
      Convert coordinates back: orig_x = sx/4 + subj_left
                                orig_y = sy/4 + subj_top

    Pass 2 — Full image 2x upscale (fallback):
      If head zone fails, try the whole image at 2x.

    Returns (fx, fy, fw, fh) in ORIGINAL image coordinates, or None.
    """
    oh, ow = rgb_arr.shape[:2]

    # ── Pass 1: Head zone crop + 4x upscale ───────────────────────────
    if all(v is not None for v in [subj_top, subj_bottom, subj_left, subj_right]):
        subj_h      = subj_bottom - subj_top
        zone_y0     = subj_top
        zone_y1     = subj_top + int(subj_h * 0.38)
        zone_y1     = min(oh, zone_y1)
        zone_x0     = max(0, subj_left)
        zone_x1     = min(ow, subj_right)

        if zone_y1 > zone_y0 and zone_x1 > zone_x0:
            region  = rgb_arr[zone_y0:zone_y1, zone_x0:zone_x1, :3]
            rh, rw  = region.shape[:2]
            SCALE   = 4.0
            up      = cv2.resize(region, (int(rw*SCALE), int(rh*SCALE)),
                                 interpolation=cv2.INTER_LANCZOS4)
            gray    = cv2.equalizeHist(cv2.cvtColor(up, cv2.COLOR_RGB2GRAY))
            face    = run_cascade(gray)
            if face is not None:
                sx, sy, sw, sh = face
                return (
                    int(sx / SCALE) + zone_x0,
                    int(sy / SCALE) + zone_y0,
                    int(sw / SCALE),
                    int(sh / SCALE),
                )

    # ── Pass 2: Full image 2x upscale ─────────────────────────────────
    SCALE = 2.0
    up    = cv2.resize(rgb_arr[:, :, :3],
                       (int(ow*SCALE), int(oh*SCALE)),
                       interpolation=cv2.INTER_LANCZOS4)
    gray  = cv2.equalizeHist(cv2.cvtColor(up, cv2.COLOR_RGB2GRAY))
    face  = run_cascade(gray)
    if face is not None:
        sx, sy, sw, sh = face
        return (int(sx/SCALE), int(sy/SCALE), int(sw/SCALE), int(sh/SCALE))

    return None

def passport_crop(image: Image.Image, w_mm: float, h_mm: float) -> Image.Image:
    """
    ICAO-compliant passport crop.

    Horizontal: face_cx from detection (correct for any tilt/angle)
                falls back to subj_cx if no face found
    Vertical:   crown_y (above face bbox) + ICAO top clearance
    Frame:      head_h / HEAD_FILL → exact aspect ratio
    """
    iw, ih = image.size
    aspect = w_mm / h_mm

    # ── Subject bounds from alpha ──────────────────────────────────────
    alpha = np.array(image.split()[3])
    rows  = np.any(alpha > 30, axis=1)
    cols  = np.any(alpha > 30, axis=0)
    if not rows.any():
        return image

    subj_top    = int(np.argmax(rows))
    subj_bottom = int(len(rows) - np.argmax(rows[::-1]) - 1)
    subj_left   = int(np.argmax(cols))
    subj_right  = int(len(cols)  - np.argmax(cols[::-1])  - 1)
    subj_cx     = (subj_left + subj_right) // 2
    subj_h      = subj_bottom - subj_top

    # ── Face detection on full upscaled image ─────────────────────────
    img_arr = np.array(image)
    face    = detect_face_fullimage(img_arr, subj_top, subj_bottom, subj_left, subj_right)

    if face is not None:
        fx, fy, fw, fh = face

        # Crown: CROWN_FRAC above face bbox top
        crown_y = fy - int(fh * CROWN_FRAC)
        chin_y  = fy + fh
        head_h  = chin_y - crown_y          # fh × (1 + CROWN_FRAC)

        # Horizontal: face center IS the correct center
        cx = fx + fw // 2

    else:
        # Fallback: no face detected — use top of subject + subject center
        head_h  = int(subj_h * 0.20)
        crown_y = subj_top
        cx      = subj_cx

    # ── Frame dimensions (ICAO) ────────────────────────────────────────
    frame_h   = int(head_h / HEAD_FILL)
    frame_w   = int(frame_h * aspect)

    # ── Position ───────────────────────────────────────────────────────
    top_clear = int(frame_h * TOP_FILL)
    y0 = crown_y - top_clear
    y1 = y0 + frame_h
    x0 = cx - frame_w // 2
    x1 = x0 + frame_w

    # ── Clamp ──────────────────────────────────────────────────────────
    if x0 < 0:   x1 -= x0;        x0 = 0
    if x1 > iw:  x0 -= (x1 - iw); x1 = iw
    if y0 < 0:   y1 -= y0;        y0 = 0
    if y1 > ih:  y0 -= (y1 - ih); y1 = ih
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(iw, int(x1)), min(ih, int(y1))

    cropped = image.crop((x0, y0, x1, y1))

    # ── Enforce exact aspect ratio ─────────────────────────────────────
    cw, ch = cropped.size
    if cw == 0 or ch == 0:
        return image
    curr = cw / ch
    if abs(curr - aspect) > 0.015:
        if curr > aspect:
            nw  = int(ch * aspect)
            off = (cw - nw) // 2
            cropped = cropped.crop((off, 0, off + nw, ch))
        else:
            nh = int(cw / aspect)
            cropped = cropped.crop((0, 0, cw, nh))

    return cropped

def apply_bg(image, bg_rgb):
    image = image.convert("RGBA")
    bg = Image.new("RGBA", image.size, bg_rgb + (255,))
    bg.alpha_composite(image)
    return bg.convert("RGB")

def subtle_enhance(image):
    image = ImageEnhance.Brightness(image).enhance(1.03)
    image = ImageEnhance.Contrast(image).enhance(1.05)
    image = ImageEnhance.Color(image).enhance(1.02)
    image = ImageEnhance.Sharpness(image).enhance(1.20)
    return image

def clean_upscale(image):
    w, h = image.size
    img = image.resize((w * 2, h * 2), Image.LANCZOS)
    arr = np.array(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    gauss = cv2.GaussianBlur(bgr, (0, 0), 1.5)
    bgr = cv2.addWeighted(bgr, 1.25, gauss, -0.25, 0)
    bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h=2, hColor=2,
                                           templateWindowSize=7, searchWindowSize=21)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def mm_to_px(mm, dpi):
    return int(round(mm * dpi / 25.4))

def generate_sheet(photo, copies, dpi=300, gap_mm=3.0, margin_mm=8.0):
    sw = mm_to_px(210, dpi); sh = mm_to_px(297, dpi)
    gap = mm_to_px(gap_mm, dpi); margin = mm_to_px(margin_mm, dpi)
    pw, ph = photo.size
    best_cols, best_rows = 1, copies
    for cols in range(1, copies + 1):
        rows = math.ceil(copies / cols)
        if (cols*pw + (cols-1)*gap + 2*margin <= sw and
                rows*ph + (rows-1)*gap + 2*margin <= sh):
            best_cols, best_rows = cols, rows
    sheet = Image.new("RGB", (sw, sh), (255, 255, 255))
    count = 0
    for row in range(best_rows):
        for col in range(best_cols):
            if count >= copies: break
            sheet.paste(photo, (margin + col*(pw+gap), margin + row*(ph+gap)))
            count += 1
    return sheet

def run_pipeline(raw_bytes, preset, bg_color, custom_w, custom_h,
                 dpi=300, for_preview=False):
    p    = PRESETS.get(preset, PRESETS["passport_india"])
    w_mm = custom_w if preset == "custom" else p["w"]
    h_mm = custom_h if preset == "custom" else p["h"]
    img  = Image.open(io.BytesIO(raw_bytes))
    img  = fix_exif_rotation(img)
    img  = img.convert("RGBA")
    no_bg    = remove_background(img)
    cropped  = passport_crop(no_bg, w_mm, h_mm)
    with_bg  = apply_bg(cropped, hex_to_rgb(bg_color))
    enhanced = subtle_enhance(with_bg)
    if not for_preview:
        enhanced = clean_upscale(enhanced)
    tw = mm_to_px(w_mm, dpi); th = mm_to_px(h_mm, dpi)
    return enhanced.resize((tw, th), Image.LANCZOS)

@app.get("/")
async def index():
    return FileResponse("index.html")

@app.get("/health")
def health():
    return {"status": "ok", "version": "18.0"}

@app.post("/preview")
async def preview(
    file: UploadFile = File(...),
    preset: str = Form("passport_india"),
    bg_color: str = Form("#ffffff"),
    custom_w_mm: float = Form(35.0),
    custom_h_mm: float = Form(45.0),
):
    try:
        raw   = await file.read()
        photo = run_pipeline(raw, preset, bg_color,
                             custom_w_mm, custom_h_mm, dpi=150, for_preview=True)
        photo.thumbnail((700, 900), Image.LANCZOS)
        out = io.BytesIO()
        photo.save(out, format="JPEG", quality=93)
        out.seek(0)
        return StreamingResponse(out, media_type="image/jpeg")
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/process")
async def process(
    file: UploadFile = File(...),
    preset: str = Form("passport_india"),
    bg_color: str = Form("#ffffff"),
    copies: int = Form(8),
    dpi: int = Form(300),
    custom_w_mm: float = Form(35.0),
    custom_h_mm: float = Form(45.0),
    output_format: str = Form("PNG"),
):
    try:
        raw   = await file.read()
        photo = run_pipeline(raw, preset, bg_color,
                             custom_w_mm, custom_h_mm, dpi=dpi, for_preview=False)
        sheet = generate_sheet(photo, copies=copies, dpi=dpi)
        out   = io.BytesIO()
        fmt   = output_format.upper()
        if fmt == "PDF":
            sheet.save(out, format="PDF", resolution=dpi)
            media, fname = "application/pdf", "photo_sheet.pdf"
        else:
            sheet.save(out, format="PNG", dpi=(dpi, dpi), optimize=True)
            media, fname = "image/png", "photo_sheet.png"
        out.seek(0)
        return StreamingResponse(out, media_type=media,
            headers={"Content-Disposition": f"attachment; filename={fname}"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
