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
import requests
from urllib.parse import urlparse
from time import perf_counter

try:
    from rembg import new_session
    REMBG_SESSION = new_session("isnet-general-use")
except Exception:
    REMBG_SESSION = None

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

DEBUG_SELECT = bool(int(os.getenv("DEBUG_SELECT", "0")))

# ---------- Env / Gemini ----------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("⚠️ GEMINI_API_KEY not found in .env")

genai.configure(api_key=GEMINI_API_KEY)

PREFERRED_GEMINI = os.getenv("GEMINI_MODEL")
DISABLE_GEMINI = bool(int(os.getenv("DISABLE_GEMINI", "0")))
USE_GEMINI_NANO_BANANA = bool(int(os.getenv("USE_GEMINI_NANO_BANANA", "1")))  # enhancement toggle

FALLBACK_CANDIDATES = [
    "gemini-1.5-flash",
    "gemini-1.5-flash-001",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash-8b",
    "gemini-1.0-pro-vision-001",
]

IMAGE_MODEL_CANDIDATES = [
    os.getenv("GEMINI_IMAGE_MODEL") or "",
    "gemini-2.0-flash-preview-image-generation",
    "gemini-2.5-flash-image",
]


def _resolve_gemini_model() -> str:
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
        for c in IMAGE_MODEL_CANDIDATES:
            if c:
                logger.warning("Falling back to image model candidate: %s", c)
                return c
    except Exception as e:
        logger.warning("Could not list image models (%s). Falling back.", e)
        return "gemini-2.0-flash-preview-image-generation"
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

try:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )
except Exception:
    pass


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
    frame_interval: int | None = 3
    num_enhanced: int | None = 3
    keep_candidates: int | None = 24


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


def _normalize_youtube_url(url: str) -> str:
    """
    Convert shorts/links to a canonical watch URL when possible.
    e.g. https://youtube.com/shorts/<ID> -> https://www.youtube.com/watch?v=<ID>
         https://youtu.be/<ID>          -> https://www.youtube.com/watch?v=<ID>
    """
    try:
        u = urlparse(url)
        host = (u.hostname or "").lower().replace("www.", "")
        path = u.path or ""
        if host == "youtu.be":
            vid = path.strip("/").split("/")[0]
            if vid:
                return f"https://www.youtube.com/watch?v={vid}"
        if "youtube.com" in host and path.startswith("/shorts/"):
            parts = [p for p in path.split("/") if p]
            vid = parts[1] if len(parts) > 1 else ""
            if vid:
                return f"https://www.youtube.com/watch?v={vid}"
        return url
    except Exception:
        return url


def download_youtube_video(youtube_url: str) -> str:
    """
    Robust download via yt-dlp.
    - Normalize Shorts -> watch
    - Retry/backoff, headers, optional cookies (YTDLP_COOKIES)
    """
    youtube_url = _normalize_youtube_url(youtube_url)

    def _try_download(temp_dir: str, format_selector: str | None) -> str:
        target_template = os.path.join(temp_dir, "video.%(ext)s")
        UA = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
        ydl_opts = {
            "format": format_selector or "bv*+ba/b[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": target_template,
            "retries": 20,
            "fragment_retries": 20,
            "file_access_retries": 5,
            "continuedl": True,
            "concurrent_fragment_downloads": 1,
            "http_chunk_size": 1 * 1024 * 1024,
            "socket_timeout": 30,
            "noplaylist": True,
            "quiet": True,
            "nopart": False,
            "overwrites": True,
            "geo_bypass": True,
            "force_ipv4": True,
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
            "http_headers": {
                "User-Agent": UA,
                "Accept": "*/*",
                "Accept-Language": "en-US,en;q=0.9",
                "Sec-Fetch-Mode": "navigate",
            },
        }
        cookiefile = os.getenv("YTDLP_COOKIES")
        if cookiefile and os.path.exists(cookiefile):
            ydl_opts["cookiefile"] = cookiefile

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
                return _try_download(temp_dir, "bv*[ext=mp4][height<=720]+ba[ext=m4a]/b[ext=mp4]/best")
            except Exception as e2:
                raise DownloadError(f"Primary and fallback downloads failed: {e1} | {e2}")
    except Exception:
        raise


def extract_frames(video_path: str, interval: int = 1) -> List[str]:
    """Extract frames every `interval` seconds as JPEGs (quality=92)."""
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


# ---------- Frame scoring ----------
def _exposure_score(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = hist.sum() + 1e-6
    pct_dark = hist[:8].sum() / total
    pct_bright = hist[-8:].sum() / total
    return float(1.0 - min(1.0, (pct_dark + pct_bright)))


def _contrast_score(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    v = lap.var()
    return float(np.tanh(v / 500.0))


def _quick_saliency_mask(bgr: np.ndarray) -> np.ndarray:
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
    salmap = cv2.GaussianBlur(salmap, (0, 0), 1.0)
    _, m = cv2.threshold(salmap, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    return m


def _subject_size_center_score(mask: np.ndarray) -> float:
    H, W = mask.shape
    area = (mask > 127).mean()
    if area <= 1e-4:
        return 0.0
    ys, xs = np.where(mask > 127)
    cy, cx = ys.mean(), xs.mean()
    dy = abs(cy - H / 2) / (H / 2)
    dx = abs(cx - W / 2) / (W / 2)
    center_pen = np.clip(np.hypot(dx, dy), 0, 1)
    area_target = np.exp(-((area - 0.38) ** 2) / (2 * 0.12 ** 2))
    return float(area_target * (1.0 - center_pen))


def _is_cut(prev_gray: np.ndarray, gray: np.ndarray, thr: float = 0.38) -> bool:
    h1 = cv2.calcHist([prev_gray], [0], None, [64], [0, 256])
    h2 = cv2.calcHist([gray], [0], None, [64], [0, 256])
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
        sharp_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp = float(np.tanh(sharp_raw / 400.0))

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
    if not frames:
        raise ValueError("No frames to evaluate.")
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
        items.append({"idx": int(idx), "path": path, "score": round(float(s), 4), "jpeg": _make_center_crop_jpeg(path)})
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

    path_by_idx = {i: p for i, p, _ in scored}
    if best_idx not in path_by_idx:
        best_idx = top[0][0]
    return path_by_idx[best_idx], best_idx


# ---------- Segmentation ----------
def _tight_crop_rgba(img_rgba: Image.Image, pad: int = 12) -> Image.Image:
    a = np.array(img_rgba.split()[-1])
    ys, xs = np.where(a > 0)
    if len(xs) == 0 or len(ys) == 0:
        return img_rgba
    x0, x1 = max(0, xs.min() - pad), min(a.shape[1], xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(a.shape[0], ys.max() + 1 + pad)
    return img_rgba.crop((x0, y0, x1, y1))


def _yolov8_segment_to_rgba(bgr: np.ndarray) -> Image.Image:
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
    masks = res[0].masks.data.cpu().numpy()
    best_idx, best_score = -1, -1.0
    for i, m in enumerate(masks):
        m8 = (m > 0.5).astype(np.uint8) * 255
        ys, xs = np.where(m8 > 0)
        if xs.size == 0:
            continue
        area = xs.size
        mx, my = xs.mean(), ys.mean()
        dist = np.hypot(mx - cx, my - cy) + 1.0
        score = area / dist
        if score > best_score:
            best_idx, best_score = i, score
    if best_idx < 0:
        raise RuntimeError("No valid YOLOv8 mask chosen")
    m8 = (masks[best_idx] > 0.5).astype(np.uint8) * 255
    m8 = cv2.GaussianBlur(m8, (0, 0), 1.3)
    rgba = np.dstack([bgr[..., ::-1], m8])  # BGR->RGB + alpha
    return Image.fromarray(rgba, "RGBA")


def segment_product_image(image_path: str, method: str = "rembg", crop: bool = True) -> str:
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
        base_mask_bytes = remove(data, only_mask=True, post_process_mask=True, session=REMBG_SESSION)
        tuned_mask_bytes = remove(
            data, only_mask=True, alpha_matting=True,
            alpha_matting_foreground_threshold=210,
            alpha_matting_background_threshold=20,
            alpha_matting_erode_size=5,
            post_process_mask=True, session=REMBG_SESSION
        )

        base_mask = Image.open(io.BytesIO(base_mask_bytes)).convert("L")
        tuned_mask = Image.open(io.BytesIO(tuned_mask_bytes)).convert("L")
        merged = ImageChops.lighter(base_mask, tuned_mask)

        m = np.array(merged)
        _, m_bin = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_CLOSE, k, iterations=2)
        m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, k, iterations=1)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
        if num_labels > 1:
            H, W = m_bin.shape
            cx, cy = W / 2.0, H / 2.0
            areas = stats[1:, cv2.CC_STAT_AREA]
            centers = centroids[1:, :]
            dists = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy)
            scores = areas / (dists + 1.0)
            best_label = 1 + int(np.argmax(scores))
            keep = np.where(labels == best_label, 255, 0).astype(np.uint8)
        else:
            keep = m_bin

        keep_blur = cv2.GaussianBlur(keep, (0, 0), sigmaX=1.5, sigmaY=1.5)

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

    # Variant 0
    bg0 = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
    fg0, pos0 = _fit_product(fg, bg0.size, margin=0.10)
    shadow0 = _add_soft_shadow(fg0, offset=(24, 24), blur=22, opacity=110)
    bg0.alpha_composite(shadow0, dest=pos0)
    bg0.alpha_composite(fg0, dest=pos0)
    p0 = image_path.replace(".png", "_enhanced_0.png")
    bg0.save(p0); out_paths.append(p0)

    # Variant 1
    bg1 = _vertical_gradient(bg0.size, top_rgb=(245, 246, 248), bottom_rgb=(224, 226, 232))
    fg1, pos1 = _fit_product(fg, bg1.size, margin=0.10)
    shadow1 = _add_soft_shadow(fg1, offset=(20, 28), blur=24, opacity=120)
    bg1.alpha_composite(shadow1, dest=pos1)
    bg1.alpha_composite(fg1, dest=pos1)
    p1 = image_path.replace(".png", "_enhanced_1.png")
    bg1.save(p1); out_paths.append(p1)

    # Variant 2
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


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _save_gemini_images(resp, out_root: str, limit: int = 1) -> list[str]:
    paths = []
    count = 0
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
    try:
        im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        w, h = im.size
        s = max(w, h)
        if s > max_side:
            scale = max_side / float(s)
            im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return png_bytes


def _composite_with_mask(orig_jpeg_or_png_bytes: bytes, mask_png_bytes: bytes, tight_crop: bool = True) -> Image.Image:
    base = Image.open(io.BytesIO(orig_jpeg_or_png_bytes)).convert("RGBA")
    mask_img = Image.open(io.BytesIO(mask_png_bytes)).convert("L").resize(base.size, Image.LANCZOS)
    m = np.array(mask_img)
    _, m_bin = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_bin = cv2.GaussianBlur(m_bin, (0, 0), 1.2)
    alpha = Image.fromarray(m_bin, mode="L")
    out = Image.new("RGBA", base.size, (0, 0, 0, 0))
    out.paste(base, mask=alpha)
    if tight_crop:
        out = _tight_crop_rgba(out, pad=12)
    return out


def enhance_image_with_gemini(segmented_png_path: str, num_outputs: int = 3) -> list[str]:
    if DISABLE_GEMINI or not USE_GEMINI_NANO_BANANA:
        logger.info("Gemini enhancer disabled by config.")
        return []
    n = max(1, min(3, int(num_outputs)))
    raw_png = _read_png_bytes(segmented_png_path)
    png_bytes = _resize_png_alpha_bytes(raw_png, max_side=1024)
    prompts = [
        ("Use the provided PNG product EXACTLY AS-IS (pixels, colors, shape, edges). "
         "Do NOT modify or regenerate the product; ONLY create a realistic studio BACKGROUND and soft SHADOW, "
         "then COMPOSITE the unchanged product. Style: seamless WHITE cyclorama; subtle softbox falloff."),
        ("Use the provided PNG product EXACTLY AS-IS. Background only. Style: warm WOOD tabletop, morning light, gentle DOF."),
        ("Use the provided PNG product EXACTLY AS-IS. Background only. Style: brand blue #1E88E5 gradient with subtle vignette."),
    ][:n]

    model_name = RESOLVED_GEMINI_IMAGE_MODEL
    out_paths: list[str] = []

    if model_name == "gemini-2.0-flash-preview-image-generation":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        headers = {"Content-Type": "application/json"}
        modality_orders = [["TEXT", "IMAGE"], ["IMAGE", "TEXT"]]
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
                    "generationConfig": {"temperature": 0.2, "responseModalities": modalities}
                }
                try:
                    r = requests.post(url, headers=headers, json=body, timeout=60)
                    if r.status_code == 429:
                        logger.warning("Gemini image quota (429); aborting further prompts.")
                        break
                    if r.status_code >= 400:
                        logger.warning("Gemini REST call failed (%s) %s", r.status_code, r.text[:200])
                        continue
                    resp_json = r.json()
                    root = segmented_png_path.rsplit(".", 1)[0] + f"_nb_{i}"
                    imgs = _save_inline_images_from_json(resp_json, root, limit=1)
                    if imgs:
                        out_paths.extend(imgs); got_image = True; break
                except Exception as e:
                    logger.warning("Gemini REST enhancement failed: %s", e)
            if not got_image:
                logger.warning("No image returned for prompt %d", i)
        return out_paths

    model = _gemini_image_model()
    for i, prompt in enumerate(prompts, start=1):
        try:
            resp = model.generate_content(
                [{"text": prompt + " Output exactly one finished photo."},
                 {"mime_type": "image/png", "data": png_bytes}],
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


def segment_product_image_with_gemini(image_path: str, product_hint: str | None = None) -> tuple[str, bool]:
    """
    Gemini-FIRST segmentation.
    If model is 'gemini-2.0-flash-preview-image-generation', use REST with responseModalities
    (try IMAGE->TEXT then TEXT->IMAGE) to force an IMAGE (mask). For other models use SDK.
    Returns (segmented_png_path, used_gemini: bool). Falls back to rembg/YOLO if Gemini fails.
    """
    if DISABLE_GEMINI:
        raise RuntimeError("Gemini disabled by config")

    base_prompt = (
        "Return a single-image, black-and-white segmentation mask as a PNG. "
        "White (255) = ONLY the target product. Black (0) = everything else. "
        "No text, borders, watermarks, or captions—JUST the mask."
    )
    if product_hint:
        base_prompt += f" Target product: {product_hint}. If multiple similar items exist, pick the most prominent."

    raw = _read_image_bytes(image_path)
    mime = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    model_name = RESOLVED_GEMINI_IMAGE_MODEL

    # --- REST path for 2.0 preview image-generation (must set responseModalities) ---
    if model_name == "gemini-2.0-flash-preview-image-generation":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        headers = {"Content-Type": "application/json"}
        modality_orders = [["IMAGE", "TEXT"], ["TEXT", "IMAGE"]]

        for modalities in modality_orders:
            body = {
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"text": base_prompt},
                        {"inline_data": {"mime_type": mime, "data": _b64(raw)}}
                    ]
                }],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseModalities": modalities
                }
            }
            try:
                r = requests.post(url, headers=headers, json=body, timeout=60)
                if r.status_code == 429:
                    logger.warning("Gemini REST segmentation quota (429).")
                    break
                if r.status_code >= 400:
                    logger.warning("Gemini REST segmentation failed (%s): %s", r.status_code, r.text[:300])
                    continue

                resp_json = r.json()
                root = image_path.rsplit(".", 1)[0] + "_gmask"
                masks = _save_inline_images_from_json(resp_json, root, limit=1)
                if masks:
                    mask_bytes = _read_png_bytes(masks[0])
                    rgba = _composite_with_mask(raw, mask_bytes, tight_crop=True)
                    out_path = image_path.rsplit(".", 1)[0] + "_segmented.png"
                    rgba.save(out_path)
                    return out_path, True
                else:
                    logger.warning("Gemini REST returned no inline mask with modalities %s", modalities)
            except Exception as e:
                logger.warning("Gemini REST segmentation exception (%s) with modalities %s", e, modalities)

        logger.warning("Gemini REST segmentation produced no mask; falling back to rembg/YOLO.")
        return segment_product_image(image_path, method=os.getenv("SEGMENT_METHOD", "rembg")), False

    # --- SDK path for other image models (e.g., gemini-2.5-flash-image) ---
    try:
        model = _gemini_image_model()
        resp = model.generate_content(
            [
                {"text": base_prompt},
                {"mime_type": mime, "data": raw}
            ],
            generation_config={"temperature": 0.0}
        )
        root = image_path.rsplit(".", 1)[0] + "_gmask"
        masks = _save_gemini_images(resp, root, limit=1)
        if not masks:
            raise RuntimeError("Gemini SDK did not return an inline image mask")
        mask_bytes = _read_png_bytes(masks[0])
        rgba = _composite_with_mask(raw, mask_bytes, tight_crop=True)
        out_path = image_path.rsplit(".", 1)[0] + "_segmented.png"
        rgba.save(out_path)
        return out_path, True
    except Exception as e:
        logger.warning("Gemini SDK segmentation failed (%s). Falling back to rembg/YOLO.", e)
        return segment_product_image(image_path, method=os.getenv("SEGMENT_METHOD", "rembg")), False


# ---------- Output ----------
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


# ---------- Multi-product selection ----------
def identify_products_and_best_frames_with_gemini(candidate_frames: List[str], max_images: int = 12) -> list[dict]:
    if not candidate_frames:
        return []
    if DISABLE_GEMINI:
        bf, bidx = choose_best_frame_with_gemini(candidate_frames, max_images=min(12, len(candidate_frames)))
        return [{"product_id": "p1", "name": "Product", "best_frame_path": bf, "best_frame_index": bidx}]

    scored = compute_frame_scores(candidate_frames)
    scored.sort(key=lambda t: t[2], reverse=True)
    top = scored[:min(max_images, len(scored))]
    if not top:
        bf, bidx = choose_best_frame_with_gemini(candidate_frames, max_images=min(12, len(candidate_frames)))
        return [{"product_id": "p1", "name": "Product", "best_frame_path": bf, "best_frame_index": bidx}]

    sys = (
        "You are clustering products across frames from the same YouTube video.\n"
        "Identify DISTINCT products (SKUs/items) across the images, assign ids 'p1','p2',... and for each, "
        "choose exactly ONE best frame index (from the provided indices) where the product is largest, centered, "
        "sharp, and least occluded.\n\n"
        "Return ONLY JSON:\n"
        "{ \"products\": [ {\"product_id\":\"p1\",\"name\":\"<short name>\",\"best_index\":<int>}, ... ] }"
    )

    parts: list = [{"text": sys}]
    for idx, path, score in top:
        parts.append({"text": f"Frame idx: {idx}, pre_score: {round(float(score),4)}"})
        parts.append({"mime_type": "image/jpeg", "data": _make_center_crop_jpeg(path)})

    model = _gemini_model()
    products: list[dict] = []
    try:
        resp = model.generate_content(
            parts,
            generation_config={"temperature": 0, "response_mime_type": "application/json"},
        )
        data = json.loads((resp.text or "").strip())
        path_by_idx = {i: pth for i, pth, _ in scored}
        for p in data.get("products", []):
            pid = str(p.get("product_id") or "").strip() or None
            name = str(p.get("name") or "").strip() or "Product"
            bidx = int(p.get("best_index"))
            if bidx in path_by_idx:
                products.append({
                    "product_id": pid or f"p{len(products)+1}",
                    "name": name,
                    "best_frame_path": path_by_idx[bidx],
                    "best_frame_index": bidx
                })
    except Exception as e:
        logger.warning("Gemini product clustering failed (%s). Falling back to single product.", e)

    if not products:
        bf, bidx = choose_best_frame_with_gemini(candidate_frames, max_images=min(12, len(candidate_frames)))
        products = [{"product_id": "p1", "name": "Product", "best_frame_path": bf, "best_frame_index": bidx}]

    # De-dup if same frame chosen for multiple products
    seen = set()
    unique = []
    for p in products:
        key = p["best_frame_index"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    return unique


# ---------- Endpoint ----------
@app.post("/process_video")
async def process_video(data: VideoInput):
    """
    End-to-end:
      1) Download (yt-dlp; Shorts normalization; optional cookies)
      2) Extract frames (dense for scoring)
      3) Filter to stable/sharp candidates
      4) Identify products & pick one best frame per product (Gemini)
      5) SEGMENT (Gemini-FIRST; robust REST for 2.0 preview; fallback rembg/YOLO)
      6) Enhance (Gemini-first; fallback local)
      7) Save assets + return URLs + base64 (back-compat mirrors first product)
    """
    youtube_url = (data.youtube_url or "").strip()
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

        frames = extract_frames(video_path, interval=dense_interval)
        if not frames:
            raise HTTPException(status_code=400, detail="No frames extracted from video.")
        logger.info("Frames extracted: %d (interval=%ss)", len(frames), dense_interval)
        for f in frames:
            temp_dirs.add(os.path.dirname(f))

        candidate_frames = filter_stable_sharp_frames(frames, keep=keep_candidates)
        logger.info("Candidates after stability filter: %d", len(candidate_frames))
        if not candidate_frames:
            candidate_frames = frames

        products = identify_products_and_best_frames_with_gemini(
            candidate_frames, max_images=min(12, len(candidate_frames))
        )
        logger.info("Products detected: %d", len(products))

        product_payloads = []
        orig_index_map = {p: i for i, p in enumerate(frames)}
        seg_method_env = os.getenv("SEGMENT_METHOD", "rembg").lower()

        any_gemini_seg_used = False

        for pinfo in products:
            best_frame_from_candidates = pinfo["best_frame_path"]
            best_index_original = orig_index_map.get(best_frame_from_candidates, -1)

            # --- SEGMENT: Gemini FIRST ---
            segmented_image: str | None = None
            used_gemini = False
            if not DISABLE_GEMINI:
                try:
                    segmented_image, used_gemini = segment_product_image_with_gemini(
                        best_frame_from_candidates,
                        product_hint=pinfo.get("name"),
                    )
                    any_gemini_seg_used = any_gemini_seg_used or used_gemini
                except Exception as e:
                    logger.warning("Gemini segmentation failed for %s (%s). Using fallback.", pinfo.get("product_id"), e)

            if not segmented_image:
                segmented_image = segment_product_image(best_frame_from_candidates, method=seg_method_env)

            logger.info("Segmented image for %s: %s", pinfo.get("product_id"), segmented_image)

            # --- ENHANCE: Gemini (if enabled) then local ---
            enhanced_images: List[str] = []
            if USE_GEMINI_NANO_BANANA and not DISABLE_GEMINI:
                enhanced_images = enhance_image_with_gemini(segmented_image, num_outputs=num_enhanced)
                if len(enhanced_images) < (num_enhanced or 3):
                    needed = (num_enhanced or 3) - len(enhanced_images)
                    enhanced_images += enhance_image(segmented_image, num_outputs=needed)
            else:
                enhanced_images = enhance_image(segmented_image, num_outputs=num_enhanced)

            urls = save_outputs(best_frame_from_candidates, segmented_image, enhanced_images)

            product_payloads.append({
                "product_id": pinfo["product_id"],
                "name": pinfo.get("name", "Product"),
                "best_index_original": best_index_original,
                "best_frame_b64": image_to_base64(best_frame_from_candidates),
                "segmented_b64": image_to_base64(segmented_image),
                "enhanced_b64": [image_to_base64(img) for img in enhanced_images],
                "urls": urls,
                "gemini_used_for_segmentation": used_gemini,
            })

        first = product_payloads[0] if product_payloads else None

        result = {
            "frames_extracted": len(frames),
            "candidates_considered": len(candidate_frames),
            "products": product_payloads,

            # Back-compat single-product:
            "best_index_original": first["best_index_original"] if first else -1,
            "best_frame": first["best_frame_b64"] if first else None,
            "segmented_image": first["segmented_b64"] if first else None,
            "enhanced_images": first["enhanced_b64"] if first else [],

            # Meta:
            "urls": first["urls"] if first else {"best_frame": None, "segmented_image": None, "enhanced_images": []},
            "gemini_model": RESOLVED_GEMINI_MODEL,
            "gemini_image_model": RESOLVED_GEMINI_IMAGE_MODEL,
            "gemini_used_for_selection": not DISABLE_GEMINI,
            "gemini_used_for_enhancement": USE_GEMINI_NANO_BANANA and not DISABLE_GEMINI,
            "segmentation_method": ("gemini+fallback" if not DISABLE_GEMINI else seg_method_env),
            "any_gemini_used_for_segmentation": any_gemini_seg_used,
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
