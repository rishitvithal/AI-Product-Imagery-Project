
import os
import json
import base64
import shutil
import tempfile
import logging
import time
from typing import List, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image, ImageFilter, ImageChops
from dotenv import load_dotenv

import yt_dlp
from yt_dlp.utils import DownloadError
from moviepy.editor import VideoFileClip

import google.generativeai as genai
from rembg import remove

import numpy as np
import cv2
import io
import random
import requests  # <-- for REST path to image-gen model

try:
    from rembg import new_session
    REMBG_SESSION = new_session("isnet-general-use")  # higher quality, safer on dark objects
except Exception:
    REMBG_SESSION = None


# ---------- Logging ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

DEBUG_SELECT = bool(int(os.getenv("DEBUG_SELECT", "0")))

# ---------- Env ----------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("⚠️ GEMINI_API_KEY not found in .env")

# Use stable v1 API (avoids v1beta model 404s)
genai.configure(api_key=GEMINI_API_KEY)

# Optional env knobs
PREFERRED_GEMINI = os.getenv("GEMINI_MODEL")  # e.g. "gemini-1.5-flash-001"
DISABLE_GEMINI = bool(int(os.getenv("DISABLE_GEMINI", "0")))
USE_GEMINI_NANO_BANANA = bool(int(os.getenv("USE_GEMINI_NANO_BANANA", "1")))  # enhancement on/off

FALLBACK_CANDIDATES = [
    "gemini-1.5-flash",
    "gemini-1.5-flash-001",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash-8b",
    "gemini-1.0-pro-vision-001",  # last resort
]

# Prefer models you actually have quota for.
# Put 2.0 image-gen (preview) first since your project shows quota for it.
IMAGE_MODEL_CANDIDATES = [
    os.getenv("GEMINI_IMAGE_MODEL") or "",
    "gemini-2.0-flash-preview-image-generation",  # you have quota for this per your screenshot
    "gemini-2.5-flash-image",                     # if/when you gain access
    # "gemini-2.5-flash-image-preview",           # uncomment if you explicitly gain preview access
]


def _resolve_gemini_model() -> str:
    """Pick a text+vision model that supports generateContent, preferring Flash variants."""
    candidates = [PREFERRED_GEMINI] if PREFERRED_GEMINI else []
    candidates += [m for m in FALLBACK_CANDIDATES if m not in candidates]
    try:
        listing = list(genai.list_models())
        supported = {
            m.name.split("/", 1)[1]
            for m in listing
            if getattr(m, "supported_generation_methods", None)
            and "generateContent" in m.supported_generation_methods
        }
        for c in candidates:
            if c and c in supported:
                logger.info("Using Gemini model: %s", c)
                return c
        if supported:
            logger.warning("No preferred Gemini model available. Supported: %s", sorted(supported)[:10])
            return sorted(supported)[0]
        logger.warning("No models reported by API; using first candidate.")
        return candidates[0]
    except Exception as e:
        logger.warning("Could not list Gemini models (%s). Falling back to first candidate.", e)
        return candidates[0]


def _resolve_gemini_image_model() -> str:
    """Resolve the image generation/editing model."""
    try:
        listing = list(genai.list_models())
        supported = {
            m.name.split("/", 1)[1]
            for m in listing
            if getattr(m, "supported_generation_methods", None)
            and "generateContent" in m.supported_generation_methods
        }
        for c in IMAGE_MODEL_CANDIDATES:
            if c and c in supported:
                logger.info("Using Gemini IMAGE model: %s", c)
                return c
        # fallback to first non-empty candidate
        for c in IMAGE_MODEL_CANDIDATES:
            if c:
                logger.warning("Falling back to image model candidate: %s", c)
                return c
    except Exception as e:
        logger.warning("Could not list image models (%s). Falling back.", e)
        # safest default for your current quota:
        return "gemini-2.0-flash-preview-image-generation"
    # safety net:
    return "gemini-2.0-flash-preview-image-generation"


RESOLVED_GEMINI_MODEL = _resolve_gemini_model()
RESOLVED_GEMINI_IMAGE_MODEL = _resolve_gemini_image_model()

def _gemini_model() -> genai.GenerativeModel:
    return genai.GenerativeModel(RESOLVED_GEMINI_MODEL)

def _gemini_image_model() -> genai.GenerativeModel:
    return genai.GenerativeModel(RESOLVED_GEMINI_IMAGE_MODEL)


# ---------- FastAPI ----------
app = FastAPI(title="AI Product Imagery Backend")

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount("/images", StaticFiles(directory=OUTPUT_DIR), name="images")

# CORS (optional)
try:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )
except Exception:
    pass

# Request logging middleware
from time import perf_counter
@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = perf_counter()
    logger.info("➡️  %s %s", request.method, request.url.path)
    resp = await call_next(request)
    logger.info("✅ %s %s -> %s (%.1f ms)", request.method, request.url.path, resp.status_code, (perf_counter()-t0)*1000)
    return resp


# ---------- Models ----------
class VideoInput(BaseModel):
    youtube_url: str
    frame_interval: int | None = 3      # seconds between raw sampling (we densify to 1s internally)
    num_enhanced: int | None = 3        # how many enhanced images to produce
    keep_candidates: int | None = 24    # how many high-score frames to consider


# ---------- Utils ----------
def _read_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def _read_png_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def _unique_prefix() -> str:
    import uuid
    return uuid.uuid4().hex[:8]


# ---------- Download & Frames (hardened) ----------
def download_youtube_video(youtube_url: str) -> str:
    """
    Robustly downloads a YouTube video and returns the .mp4 path.
    - resume partial downloads, chunked HTTP, retries/backoff
    - fallback to 720p selector if primary fails
    """
    def _try_download(temp_dir: str, format_selector: str | None) -> str:
        target_template = os.path.join(temp_dir, "video.%(ext)s")
        ydl_opts = {
            "format": "bv*[ext=mp4][height<=1080][fps<=60]+ba[ext=m4a]/b[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": target_template,
            "retries": 15,
            "fragment_retries": 15,
            "file_access_retries": 5,
            "continuedl": True,
            "concurrent_fragment_downloads": 1,
            "http_chunk_size": 1 * 1024 * 1024,  # 1 MiB
            "socket_timeout": 30,
            "retry_sleep_functions": {
                "http":     lambda n: min(2 ** n, 30),
                "fragment": lambda n: min(2 ** n, 30),
                "extractor":lambda n: min(2 ** n, 30),
            },
            "noplaylist": True,
            "quiet": True,
            "nopart": False,
            "overwrites": True,
        }
        if format_selector:
            ydl_opts["format"] = format_selector

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([youtube_url])

        mp4 = os.path.join(temp_dir, "video.mp4")
        if not os.path.exists(mp4):
            files = [f for f in os.listdir(temp_dir) if f.startswith("video.")]
            if not files:
                raise ValueError("Video download failed (no files).")
            files.sort(key=lambda x: (x.endswith(".mp4"), len(x)), reverse=True)
            shutil.move(os.path.join(temp_dir, files[0]), mp4)

        if not os.path.exists(mp4):
            raise ValueError("Video download failed (no mp4).")
        return mp4

    temp_dir = tempfile.mkdtemp()
    try:
        try:
            return _try_download(temp_dir, None)
        except Exception as e1:
            logger.warning("Primary download failed: %s. Retrying with 720p fallback...", e1)
            time.sleep(2.0)
            try:
                return _try_download(
                    temp_dir,
                    "bv*[ext=mp4][height<=720]+ba[ext=m4a]/b[ext=mp4]/best"
                )
            except Exception as e2:
                raise DownloadError(f"Primary and fallback downloads failed: {e1} | {e2}")
    except Exception:
        raise


def extract_frames(video_path: str, interval: int = 1) -> List[str]:
    """
    Extract frames every `interval` seconds as JPEGs (quality=92).
    """
    frames: List[str] = []
    with VideoFileClip(video_path) as clip:
        duration = int(clip.duration) if clip.duration else 0
        if duration <= 0:
            return frames
        step = max(1, int(interval))
        for t in range(0, duration, step):
            frame = clip.get_frame(t)
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            Image.fromarray(frame).save(tmp.name, format="JPEG", quality=92)
            frames.append(tmp.name)
    return frames


# ---------- Deterministic frame scoring ----------
def _exposure_score(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray],[0],None,[256],[0,256]).ravel()
    total = hist.sum() + 1e-6
    pct_dark = hist[:8].sum() / total
    pct_bright = hist[-8:].sum() / total
    return float(1.0 - min(1.0, (pct_dark + pct_bright)))  # 1 good, 0 bad

def _contrast_score(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    v = lap.var()
    return float(np.tanh(v / 500.0))  # 0..1

def _quick_saliency_mask(bgr: np.ndarray) -> np.ndarray:
    # Try OpenCV spectral residual; fallback to gradient magnitude
    try:
        sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        ok, salmap = sal.computeSaliency(bgr)
        if not ok:
            raise RuntimeError("saliency failed")
    except Exception:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        salmap = np.hypot(gx, gy)
        salmap = (salmap - salmap.min()) / (salmap.max() - salmap.min() + 1e-6)
    salmap = (salmap * 255).astype(np.uint8)
    salmap = cv2.GaussianBlur(salmap, (0,0), 1.0)
    _, m = cv2.threshold(salmap, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    return m

def _subject_size_center_score(mask: np.ndarray) -> float:
    H, W = mask.shape
    area = (mask > 127).mean()
    if area <= 1e-4:
        return 0.0
    ys, xs = np.where(mask > 127)
    cy, cx = ys.mean(), xs.mean()
    dy = abs(cy - H/2) / (H/2)
    dx = abs(cx - W/2) / (W/2)
    center_pen = np.clip(np.hypot(dx, dy), 0, 1)
    area_target = np.exp(-((area - 0.38) ** 2) / (2 * 0.12 ** 2))
    return float(area_target * (1.0 - center_pen))

def _is_cut(prev_gray: np.ndarray, gray: np.ndarray, thr: float = 0.38) -> bool:
    h1 = cv2.calcHist([prev_gray],[0],None,[64],[0,256])
    h2 = cv2.calcHist([gray],[0],None,[64],[0,256])
    corr = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
    return corr < thr

def compute_frame_scores(frames: List[str]) -> list[tuple[int, str, float]]:
    scored: list[tuple[int, str, float]] = []
    prev_gray = None

    for i, path in enumerate(frames):
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        if max(h, w) > 960:
            scale = 960.0 / max(h, w)
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), cv2.INTER_AREA)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # sharpness (0..1)
        sharp_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp = float(np.tanh(sharp_raw / 400.0))

        # motion (1 good, 0 bad) w/ cut handling
        if prev_gray is None or _is_cut(prev_gray, gray):
            motion_score = 1.0
            prev_gray = gray
        else:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 21, 3, 5, 1.2, 0)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            motion = float(np.clip(mag.mean() / 3.0, 0, 1))
            motion_score = 1.0 - motion
            prev_gray = gray

        exp_score = _exposure_score(gray)
        cont_score = _contrast_score(gray)
        mask = _quick_saliency_mask(bgr)
        subject_score = _subject_size_center_score(mask)

        # border/text penalty
        edge = cv2.Canny(gray, 80, 160)
        border_band = np.zeros_like(edge, dtype=bool)
        bw = max(4, int(0.02 * edge.shape[1]))
        border_band[:bw, :] = True
        border_band[-bw:, :] = True
        border_band[:, :bw] = True
        border_band[:, -bw:] = True
        border_density = (edge.astype(bool) & border_band).mean()
        border_pen = float(np.clip(border_density * 4.0, 0, 0.6))

        score = (0.30 * sharp +
                 0.20 * motion_score +
                 0.18 * subject_score +
                 0.17 * exp_score +
                 0.15 * cont_score) - border_pen

        scored.append((i, path, float(score)))

    if DEBUG_SELECT:
        top_dbg = sorted(scored, key=lambda t: t[2], reverse=True)[:12]
        logger.info("Top frames (idx, score): %s", [(i, round(s, 4)) for i, _, s in top_dbg])

    return scored


# ---------- Candidate filtering (uses scoring + temporal spacing) ----------
def filter_stable_sharp_frames(frames: List[str], keep: int = 24, resize_w: int = 640) -> List[str]:
    if not frames:
        return []
    scored = compute_frame_scores(frames)
    scored.sort(key=lambda t: t[2], reverse=True)

    keep = min(max(1, int(keep)), len(scored))
    picked: List[Tuple[int, str]] = []
    used_idx: List[int] = []
    min_gap = max(1, len(frames) // max(keep, 1))

    for idx, path, _ in scored:
        if len(picked) >= keep:
            break
        if all(abs(idx - u) >= min_gap for u in used_idx):
            picked.append((idx, path))
            used_idx.append(idx)

    if len(picked) < keep:
        for idx, path, _ in scored:
            if len(picked) >= keep:
                break
            if idx not in used_idx:
                picked.append((idx, path))
                used_idx.append(idx)

    picked.sort(key=lambda x: x[0])
    return [p for _, p in picked]


# ---------- Gemini selection (tiebreaker; Flash via resolver) ----------
def _make_center_crop_jpeg(path: str, out_w=512, out_h=512) -> bytes:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    side = int(min(w, h) * 0.85)
    left = (w - side) // 2
    top = (h - side) // 2
    im = im.crop((left, top, left + side, top + side)).resize((out_w, out_h), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue()

def choose_best_frame_with_gemini(frames: List[str], max_images: int = 12) -> tuple[str, int]:
    """
    Returns (best_frame_path, best_index_in_original_frames).
    Deterministic scoring ranks top-N; Gemini-Flash breaks ties using scores + center crops.
    """
    if not frames:
        raise ValueError("No frames to evaluate.")

    # Offline / CI toggle
    if DISABLE_GEMINI:
        scored = compute_frame_scores(frames)
        best_idx, best_path, _ = max(scored, key=lambda t: t[2])
        return best_path, best_idx

    scored = compute_frame_scores(frames)
    scored.sort(key=lambda t: t[2], reverse=True)
    top = scored[:max_images] if scored else []
    if not top:
        return frames[0], 0

    items = []
    for idx, path, s in top:
        items.append({
            "idx": int(idx),
            "path": path,
            "score": round(float(s), 4),
            "jpeg": _make_center_crop_jpeg(path)
        })

    random.shuffle(items)

    system_prompt = (
        "You are selecting ONE best e-commerce product frame.\n"
        "Hard rules, in order:\n"
        "1) Product is large (~20–65% of frame) and roughly centered.\n"
        "2) Very sharp, no motion blur.\n"
        "3) No hands/obstructions/logos/text covering the product.\n"
        "4) Clean/neutral background preferred.\n"
        "If two are close, prefer: better lighting, higher contrast, fewer artifacts.\n"
        "Return ONLY strict JSON: {\"best_index\": <int>} where <int> is one of the provided 'idx' values.\n"
    )

    parts: list = [{"text": system_prompt}]
    for it in items:
        parts.append({"text": f"IDX: {it['idx']}, PRIOR_SCORE: {it['score']}"})
        parts.append({"mime_type": "image/jpeg", "data": it["jpeg"]})

    model = _gemini_model()
    try:
        resp = model.generate_content(
            parts,
            generation_config={"temperature": 0, "response_mime_type": "application/json"},
        )
        data = json.loads((resp.text or "").strip())
        best_idx = int(data["best_index"])
    except Exception as e:
        logger.warning("Gemini selection failed (%s). Falling back to numeric top-1.", e)
        best_idx = top[0][0]

    # map idx -> path
    path_by_idx = {i: p for i, p, _ in scored}
    if best_idx not in path_by_idx:
        best_idx = top[0][0]
    return path_by_idx[best_idx], best_idx


# ---------- Segmentation ----------
def _tight_crop_rgba(img_rgba: Image.Image, pad: int = 12) -> Image.Image:
    """Crop to minimal box containing non-zero alpha, with padding."""
    a = np.array(img_rgba.split()[-1])
    ys, xs = np.where(a > 0)
    if len(xs) == 0 or len(ys) == 0:
        return img_rgba  # nothing to crop
    x0, x1 = max(0, xs.min()-pad), min(a.shape[1], xs.max()+1+pad)
    y0, y1 = max(0, ys.min()-pad), min(a.shape[0], ys.max()+1+pad)
    return img_rgba.crop((x0, y0, x1, y1))


def _yolov8_segment_to_rgba(bgr: np.ndarray) -> Image.Image:
    """
    Segment with YOLOv8-seg and return an RGBA PIL image.
    Picks the largest, most-centered instance mask.
    """
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError(f"YOLOv8 not available: {e}")

    model = YOLO(os.getenv("YOLOV8_SEG_WEIGHTS", "yolov8m-seg.pt"))
    res = model.predict(bgr, imgsz=960, conf=0.35, max_det=10, verbose=False)
    if not res or not getattr(res[0], "masks", None):
        raise RuntimeError("YOLOv8 produced no masks")

    H, W = bgr.shape[:2]
    cx, cy = W / 2.0, H / 2.0

    masks = res[0].masks.data.cpu().numpy()  # [N, H, W]
    best_idx, best_score = -1, -1.0
    for i, m in enumerate(masks):
        m8 = (m > 0.5).astype(np.uint8) * 255
        ys, xs = np.where(m8 > 0)
        if xs.size == 0:
            continue
        area = xs.size
        mx, my = xs.mean(), ys.mean()
        dist = np.hypot(mx - cx, my - cy) + 1.0
        score = area / dist  # larger + centered
        if score > best_score:
            best_idx, best_score = i, score

    if best_idx < 0:
        raise RuntimeError("No valid YOLOv8 mask chosen")

    m8 = (masks[best_idx] > 0.5).astype(np.uint8) * 255
    m8 = cv2.GaussianBlur(m8, (0, 0), 1.3)

    rgba = np.dstack([bgr[..., ::-1], m8])  # BGR->RGB and add alpha
    return Image.fromarray(rgba, "RGBA")


def segment_product_image(image_path: str, method: str = "rembg", crop: bool = True) -> str:
    """
    Segment product with either 'rembg' (default) or 'yolov8'.
    Always returns a transparent, tightly-cropped PNG.
    """
    with open(image_path, "rb") as f:
        data = f.read()

    out_rgba: Image.Image | None = None

    if method.lower() == "yolov8":
        try:
            img_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError("Failed to decode image")
            out_rgba = _yolov8_segment_to_rgba(img_bgr)
        except Exception as e:
            logger.warning("YOLOv8 segmentation failed (%s); falling back to rembg.", e)

    if out_rgba is None:
        # --- dual-pass rembg + cleanup ---
        base_mask_bytes = remove(
            data,
            only_mask=True,
            post_process_mask=True,
            session=REMBG_SESSION
        )
        tuned_mask_bytes = remove(
            data,
            only_mask=True,
            alpha_matting=True,
            alpha_matting_foreground_threshold=210,
            alpha_matting_background_threshold=20,
            alpha_matting_erode_size=5,
            post_process_mask=True,
            session=REMBG_SESSION
        )

        base_mask = Image.open(io.BytesIO(base_mask_bytes)).convert("L")
        tuned_mask = Image.open(io.BytesIO(tuned_mask_bytes)).convert("L")
        merged = ImageChops.lighter(base_mask, tuned_mask)

        m = np.array(merged)
        _, m_bin = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_CLOSE, k, iterations=2)
        m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN,  k, iterations=1)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
        if num_labels > 1:
            H, W = m_bin.shape
            cx, cy = W / 2.0, H / 2.0
            areas   = stats[1:, cv2.CC_STAT_AREA]
            centers = centroids[1:, :]
            dists = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy)
            scores = areas / (dists + 1.0)
            best_label = 1 + int(np.argmax(scores))
            keep = np.where(labels == best_label, 255, 0).astype(np.uint8)
        else:
            keep = m_bin

        keep_blur = cv2.GaussianBlur(keep, (0, 0), sigmaX=1.5, sigmaY=1.5)

        # Fallback to GrabCut if implausibly tiny
        if (keep_blur.mean() / 255.0) < 0.02:
            img_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is not None:
                H, W = img_bgr.shape[:2]
                rect = (int(W * 0.08), int(H * 0.08), int(W * 0.84), int(H * 0.84))
                gc_mask = np.zeros((H, W), np.uint8)
                bgdModel = np.zeros((1, 65), np.float64)
                fgdModel = np.zeros((1, 65), np.float64)
                try:
                    cv2.grabCut(img_bgr, gc_mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
                    gc = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                    keep_blur = cv2.GaussianBlur(gc, (0, 0), sigmaX=1.0, sigmaY=1.0)
                except Exception:
                    pass

        rgba_src = Image.open(io.BytesIO(data)).convert("RGBA")
        alpha = Image.fromarray(keep_blur).resize(rgba_src.size, Image.LANCZOS)
        out = Image.new("RGBA", rgba_src.size, (0, 0, 0, 0))
        out.paste(rgba_src, mask=alpha)
        out_rgba = out

    # Tight crop
    if crop and out_rgba is not None:
        out_rgba = _tight_crop_rgba(out_rgba, pad=12)

    segmented_path = image_path.rsplit(".", 1)[0] + "_segmented.png"
    out_rgba.save(segmented_path)
    return segmented_path


# --- Local Enhancer helpers (fallback) ---
def _add_soft_shadow(fg: Image.Image, offset=(24, 24), blur=24, opacity=110) -> Image.Image:
    w, h = fg.size
    mask = fg.split()[-1]
    solid = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shadow.paste(solid, (0, 0), mask)
    shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
    r, g, b, a = shadow.split()
    a = a.point(lambda v: int(v * (opacity / 255.0)))
    shadow = Image.merge("RGBA", (r, g, b, a))
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.alpha_composite(shadow, dest=offset)
    return canvas

def _fit_product(fg: Image.Image, bg_size=(1024, 1024), margin=0.10) -> Tuple[Image.Image, Tuple[int, int]]:
    bg_w, bg_h = bg_size
    box_w = int(bg_w * (1 - margin * 2))
    box_h = int(bg_h * (1 - margin * 2))

    fg_ratio = fg.width / fg.height
    box_ratio = box_w / box_h
    if fg_ratio > box_ratio:
        new_w = box_w
        new_h = int(new_w / fg_ratio)
    else:
        new_h = box_h
        new_w = int(new_h * fg_ratio)
    fg_resized = fg.resize((new_w, new_h), Image.LANCZOS)
    x = (bg_w - new_w) // 2
    y = (bg_h - new_h) // 2
    return fg_resized, (x, y)

def _vertical_gradient(size: Tuple[int, int], top_rgb: Tuple[int, int, int], bottom_rgb: Tuple[int, int, int]) -> Image.Image:
    w, h = size
    top = np.array(top_rgb, dtype=np.float32)
    bottom = np.array(bottom_rgb, dtype=np.float32)
    t = np.linspace(0.0, 1.0, h).reshape(h, 1)
    grad = (top * (1 - t) + bottom * t).astype(np.uint8)
    grad = np.repeat(grad, w, axis=1).reshape(h, w, 3)
    a = np.full((h, w, 1), 255, dtype=np.uint8)
    rgba = np.concatenate([grad, a], axis=2)
    return Image.fromarray(rgba, "RGBA")

def _apply_vignette(bg: Image.Image, strength: float = 0.35) -> Image.Image:
    w, h = bg.size
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r = (r / r.max()).astype(np.float32)
    alpha = (r ** 1.5) * (255 * strength)
    alpha = alpha.clip(0, 255).astype(np.uint8)
    mask = Image.fromarray(alpha, "L")
    dark = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    return Image.composite(dark, bg, mask)

def enhance_image(image_path: str, num_outputs: int = 3) -> List[str]:
    out_paths: List[str] = []
    fg = Image.open(image_path).convert("RGBA")

    # Variant 0: white background
    bg0 = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
    fg0, pos0 = _fit_product(fg, bg0.size, margin=0.10)
    shadow0 = _add_soft_shadow(fg0, offset=(24, 24), blur=22, opacity=110)
    bg0.alpha_composite(shadow0, dest=pos0)
    bg0.alpha_composite(fg0, dest=pos0)
    p0 = image_path.replace(".png", "_enhanced_0.png")
    bg0.save(p0); out_paths.append(p0)

    # Variant 1: gentle vertical gradient
    bg1 = _vertical_gradient(bg0.size, top_rgb=(245, 246, 248), bottom_rgb=(224, 226, 232))
    fg1, pos1 = _fit_product(fg, bg1.size, margin=0.10)
    shadow1 = _add_soft_shadow(fg1, offset=(20, 28), blur=24, opacity=120)
    bg1.alpha_composite(shadow1, dest=pos1)
    bg1.alpha_composite(fg1, dest=pos1)
    p1 = image_path.replace(".png", "_enhanced_1.png")
    bg1.save(p1); out_paths.append(p1)

    # Variant 2: brand color + vignette
    brand = (30, 136, 229)
    bg2 = Image.new("RGBA", (1024, 1024), brand + (255,))
    bg2 = _apply_vignette(bg2, strength=0.35)
    fg2, pos2 = _fit_product(fg, bg2.size, margin=0.10)
    shadow2 = _add_soft_shadow(fg2, offset=(18, 18), blur=22, opacity=125)
    bg2.alpha_composite(shadow2, dest=pos2)
    bg2.alpha_composite(fg2, dest=pos2)
    p2 = image_path.replace(".png", "_enhanced_2.png")
    bg2.save(p2); out_paths.append(p2)

    n = max(1, int(num_outputs))
    if n <= len(out_paths):
        return out_paths[:n]
    while len(out_paths) < n:
        src = out_paths[-1]
        root, ext = os.path.splitext(src)
        newp = f"{root}_{len(out_paths)}{ext}"
        shutil.copy(src, newp)
        out_paths.append(newp)
    return out_paths


# ---------- Gemini (Nano Banana) Enhancement ----------
def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")

def _save_gemini_images(resp, out_root: str, limit: int = 1) -> list[str]:
    """Extract inline images from a Gemini SDK response and save them as PNG."""
    paths = []
    count = 0

    # Try candidate->content->parts
    for cand in getattr(resp, "candidates", []) or []:
        content = getattr(cand, "content", None)
        if not content:
            continue
        parts = getattr(content, "parts", None) or []
        for part in parts:
            data = getattr(part, "inline_data", None)
            if data and getattr(data, "mime_type", "").startswith("image/"):
                count += 1
                p = f"{out_root}_gemi_{count}.png"
                with open(p, "wb") as f:
                    f.write(data.data)
                paths.append(p)
                if count >= limit:
                    return paths

    # Fallback: resp.parts (SDK variants)
    for part in getattr(resp, "parts", []) or []:
        data = getattr(part, "inline_data", None)
        if data and getattr(data, "mime_type", "").startswith("image/"):
            count += 1
            p = f"{out_root}_gemi_{count}.png"
            with open(p, "wb") as f:
                f.write(data.data)
            paths.append(p)
            if count >= limit:
                break

    return paths


def _save_inline_images_from_json(resp_json: dict, out_root: str, limit: int = 1) -> list[str]:
    """Extract inline images from REST JSON and save them."""
    paths, count = [], 0
    for cand in (resp_json.get("candidates") or []):
        content = cand.get("content") or {}
        for part in content.get("parts") or []:
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and str(inline.get("mimeType") or inline.get("mime_type", "")).startswith("image/"):
                data_b64 = inline.get("data")
                if data_b64:
                    count += 1
                    p = f"{out_root}_gemi_{count}.png"
                    with open(p, "wb") as f:
                        f.write(base64.b64decode(data_b64))
                    paths.append(p)
                    if count >= limit:
                        return paths
    return paths


def _resize_png_alpha_bytes(png_bytes: bytes, max_side: int = 1024) -> bytes:
    """Downscale RGBA PNG to reduce input tokens; keeps transparency."""
    try:
        im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        w, h = im.size
        s = max(w, h)
        if s > max_side:
            scale = max_side / float(s)
            im = im.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return png_bytes


def enhance_image_with_gemini(segmented_png_path: str, num_outputs: int = 3) -> list[str]:
    """
    Image enhancement via Gemini.

    - If RESOLVED_GEMINI_IMAGE_MODEL == 'gemini-2.0-flash-preview-image-generation':
        use REST with generationConfig.responseModalities set to both accepted orders
        (['TEXT','IMAGE'] then ['IMAGE','TEXT']), saving the first successful IMAGE result.
    - Else (e.g., gemini-2.5-flash-image), use the SDK path, which returns inline image parts.

    Requires helpers defined elsewhere in this file:
      _read_png_bytes, _resize_png_alpha_bytes, _b64,
      _save_inline_images_from_json, _save_gemini_images,
      and globals: RESOLVED_GEMINI_IMAGE_MODEL, GEMINI_API_KEY,
      USE_GEMINI_NANO_BANANA, DISABLE_GEMINI, _gemini_image_model().
    """
    if DISABLE_GEMINI or not USE_GEMINI_NANO_BANANA:
        logger.info("Gemini enhancer disabled by config.")
        return []

    n = max(1, min(3, int(num_outputs)))
    raw_png = _read_png_bytes(segmented_png_path)
    png_bytes = _resize_png_alpha_bytes(raw_png, max_side=1024)

    # STRICT product-preservation prompts (replace your prompts list)
    prompts = [
        (
            "Use the provided PNG product EXACTLY AS-IS (pixels, colors, shape, edges). "
            "Do NOT modify, repaint, relight, upscale, or regenerate the product; do not add logos/decals. "
            "ONLY create a realistic studio BACKGROUND and a soft contact SHADOW, then COMPOSITE the "
            "unchanged product over it. Final image must keep the product’s original pixels and alpha."
            "\nStyle: clean e-commerce hero on seamless WHITE cyclorama; subtle softbox falloff; 3:4 framing."
        ),
        (
            "Use the provided PNG product EXACTLY AS-IS (no geometry/texture/hue changes). "
            "Do NOT regenerate or alter the product; ONLY generate a BACKGROUND scene and shadow, "
            "then COMPOSITE the original unchanged product. "
            "\nStyle: warm WOOD tabletop in morning light; gentle DOF blur in the background; no props."
        ),
        (
            "Use the provided PNG product EXACTLY AS-IS (pixel-perfect). "
            "Do NOT modify color, materials, reflections, or silhouette of the product. "
            "ONLY create a BACKGROUND and realistic soft shadow and COMPOSITE the original product unchanged. "
            "\nStyle: vertical GRADIENT background matching brand blue #1E88E5 with subtle vignette; premium look."
        ),
    ][:n]

    model_name = RESOLVED_GEMINI_IMAGE_MODEL
    out_paths: list[str] = []

    # --- REST path for 2.0 image-generation model ---
    if model_name == "gemini-2.0-flash-preview-image-generation":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        headers = {"Content-Type": "application/json"}

        # Try both valid modality orders (some deployments are strict about order)
        modality_orders = [
            ["TEXT", "IMAGE"],
            ["IMAGE", "TEXT"],
        ]

        for i, prompt in enumerate(prompts, start=1):
            got_image = False
            for modalities in modality_orders:
                body = {
                    "contents": [{
                        "role": "user",
                        "parts": [
                            {"text": prompt + " Output exactly one finished photo."},
                            {"inline_data": {"mime_type": "image/png", "data": _b64(png_bytes)}}
                        ]
                    }],
                    "generationConfig": {
                        "temperature": 0.2,
                        "responseModalities": modalities
                    }
                }
                try:
                    r = requests.post(url, headers=headers, json=body, timeout=60)
                    if r.status_code == 429:
                        logger.warning("Gemini image quota (429); aborting further prompts.")
                        break
                    if r.status_code >= 400:
                        logger.warning(
                            "Gemini REST call failed (%s) with modalities %s: %s",
                            r.status_code, modalities, r.text[:300]
                        )
                        continue

                    resp_json = r.json()
                    root = segmented_png_path.rsplit(".", 1)[0] + f"_nb_{i}"
                    imgs = _save_inline_images_from_json(resp_json, root, limit=1)
                    if imgs:
                        out_paths.extend(imgs)
                        got_image = True
                        break  # stop trying other modality orders for this prompt
                    else:
                        logger.warning(
                            "No inline images returned (modalities %s) on prompt %d.",
                            modalities, i
                        )
                except Exception as e:
                    logger.warning(
                        "Gemini REST enhancement failed (modalities %s) on prompt %d: %s",
                        modalities, i, e
                    )

            if not got_image:
                logger.warning(
                    "Gemini returned no image for prompt %d after trying both modality orders.",
                    i
                )

        return out_paths

    # --- SDK path for 2.5 image models (if/when you get access) ---
    model = _gemini_image_model()
    for i, prompt in enumerate(prompts, start=1):
        try:
            resp = model.generate_content(
                [
                    {"text": prompt + " Output exactly one finished photo."},
                    {"mime_type": "image/png", "data": png_bytes},
                ],
                generation_config={"temperature": 0.2}
            )
            root = segmented_png_path.rsplit(".", 1)[0] + f"_nb_{i}"
            imgs = _save_gemini_images(resp, root, limit=1)
            if imgs:
                out_paths.extend(imgs)
            else:
                logger.warning("No inline images (SDK) on prompt %d.", i)
        except Exception as e:
            msg = str(e)
            logger.warning("Gemini SDK enhancement failed on prompt %d: %s", i, msg)
            if "429" in msg or "quota" in msg.lower():
                break

    return out_paths


def save_outputs(best_frame: str, segmented_image: str, enhanced_images: List[str]) -> dict:
    prefix = _unique_prefix()
    dest_best = os.path.join(OUTPUT_DIR, f"{prefix}_best.jpg")
    dest_seg = os.path.join(OUTPUT_DIR, f"{prefix}_segmented.png")
    shutil.copy(best_frame, dest_best)
    shutil.copy(segmented_image, dest_seg)

    urls = {
        "best_frame": f"/images/{os.path.basename(dest_best)}",
        "segmented_image": f"/images/{os.path.basename(dest_seg)}",
        "enhanced_images": [],
    }

    for i, p in enumerate(enhanced_images):
        dest = os.path.join(OUTPUT_DIR, f"{prefix}_enhanced_{i}.png")
        shutil.copy(p, dest)
        urls["enhanced_images"].append(f"/images/{os.path.basename(dest)}")

    return urls



@app.post("/process_video")
async def process_video(data: VideoInput):
    youtube_url = data.youtube_url.strip()
    interval = data.frame_interval or 3
    num_enhanced = data.num_enhanced or 3
    keep_candidates = data.keep_candidates or 24

    dense_interval = 1 if interval is None or interval > 1 else interval

    temp_dirs: set[str] = set()
    try:
        if not youtube_url:
            raise HTTPException(status_code=400, detail="youtube_url is required.")

        logger.info("Received YouTube URL: %s", youtube_url)

        video_path = download_youtube_video(youtube_url)
        logger.info("Video downloaded: %s", video_path)
        temp_dirs.add(os.path.dirname(video_path))

        # 1) Extract dense frames
        frames = extract_frames(video_path, interval=dense_interval)
        if not frames:
            raise HTTPException(status_code=400, detail="No frames extracted from video.")
        logger.info("Frames extracted: %d (interval=%ss)", len(frames), dense_interval)
        for f in frames:
            temp_dirs.add(os.path.dirname(f))

        # 2) Filter to high-score candidates
        candidate_frames = filter_stable_sharp_frames(frames, keep=keep_candidates)
        logger.info("Candidates after stability filter: %d", len(candidate_frames))
        if not candidate_frames:
            candidate_frames = frames  # fallback

        # 3) Best frame via Gemini (tiebreaker) or numeric fallback
        max_images_for_llm = min(12, len(candidate_frames))
        best_frame_from_candidates, best_idx_in_original = choose_best_frame_with_gemini(
            candidate_frames, max_images=max_images_for_llm
        )

        # map back to original index
        orig_index_map = {p: i for i, p in enumerate(frames)}
        best_index_original = orig_index_map.get(best_frame_from_candidates, -1)
        logger.info("Best frame selected: %s (idx in original: %d)", best_frame_from_candidates, best_index_original)

        # 4) Segment (rembg default; set method="yolov8" via env if desired)
        seg_method = os.getenv("SEGMENT_METHOD", "rembg").lower()
        segmented_image = segment_product_image(best_frame_from_candidates, method=seg_method)
        logger.info("Segmented image: %s", segmented_image)

        # 5) Enhance
        enhanced_images: List[str] = []
        if USE_GEMINI_NANO_BANANA and not DISABLE_GEMINI:
            enhanced_images = enhance_image_with_gemini(segmented_image, num_outputs=num_enhanced)
            # Fallback to local enhancer if Gemini yields fewer than requested
            if len(enhanced_images) < (num_enhanced or 3):
                logger.info("Falling back to local enhancer for missing shots.")
                needed = (num_enhanced or 3) - len(enhanced_images)
                enhanced_images += enhance_image(segmented_image, num_outputs=needed)
        else:
            enhanced_images = enhance_image(segmented_image, num_outputs=num_enhanced)

        logger.info("Enhanced images count: %d", len(enhanced_images))

        # 6) Save URLs
        urls = save_outputs(best_frame_from_candidates, segmented_image, enhanced_images)

        # 7) Return payload
        result = {
            "best_index_original": best_index_original,
            "frames_extracted": len(frames),
            "candidates_considered": len(candidate_frames),
            "best_frame": image_to_base64(best_frame_from_candidates),
            "segmented_image": image_to_base64(segmented_image),
            "enhanced_images": [image_to_base64(img) for img in enhanced_images],
            "urls": urls,
            "gemini_model": RESOLVED_GEMINI_MODEL,
            "gemini_image_model": RESOLVED_GEMINI_IMAGE_MODEL,
            "gemini_used_for_selection": not DISABLE_GEMINI,
            "gemini_used_for_enhancement": USE_GEMINI_NANO_BANANA and not DISABLE_GEMINI,
            "segmentation_method": seg_method,
        }
        return result

    except DownloadError as e:
        logger.exception("YouTube download failed")
        raise HTTPException(status_code=400, detail=f"YouTube download failed: {e}")
    except HTTPException:
        logger.exception("HTTPException in process_video")
        raise
    except Exception as e:
        logger.exception("Unhandled error in process_video")
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        for d in temp_dirs:
            try:
                shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass
