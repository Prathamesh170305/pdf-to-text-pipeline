"""Auto-configure the pipeline based on a quick analysis of the PDF.

Heuristics — kept deliberately conservative so the user gets sensible defaults
without having to know what any of the knobs mean.

The function returns:
    - a `PipelineConfig` ready to pass to `run_pipeline`
    - a list of human-readable bullet points explaining each choice, so the
      UI can show "why those settings".
"""
from __future__ import annotations

import io
import logging
import random
import statistics
from dataclasses import dataclass
from typing import Optional

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image

from extractors import open_doc, page_has_text, render_page_image
from ocr_engines import list_available
from pipeline import PipelineConfig

logger = logging.getLogger(__name__)


# Engine preference order when we get to pick. Ordered by overall quality on
# generic documents, with a CPU-friendly fallback at the end.
ENGINE_PRIORITY = ["paddleocr", "surya", "doctr", "easyocr", "tesseract"]


@dataclass
class PageStats:
    page_number: int
    digital: bool
    digital_chars: int
    skew_deg: float
    noise: float        # 0..1, higher = noisier scan
    contrast: float     # std of pixel intensities, lower = faded
    median_font_pt: Optional[float]


@dataclass
class AutoAnalysis:
    config: PipelineConfig
    explanation: list[str]
    stats: list[PageStats]
    digital_ratio: float
    detected_language: Optional[str]


# --------------------------------------------------------------------------- #
# Per-page analysis
# --------------------------------------------------------------------------- #
def _estimate_skew(gray: np.ndarray) -> float:
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if coords.size == 0:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    return float(angle)


def _estimate_noise(gray: np.ndarray) -> float:
    """High-frequency energy after a Laplacian — normalised so 0..1 maps to
    'clean → very noisy'. The normalisation constant is empirical."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(min(1.0, lap.var() / 5000.0))


def _median_font_pt(page: fitz.Page) -> Optional[float]:
    """Median font size of text spans on the page (in points). None if the page
    has no text layer."""
    sizes: list[float] = []
    try:
        d = page.get_text("dict")
    except Exception:
        return None
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sz = span.get("size")
                txt = span.get("text", "").strip()
                if sz and txt:
                    sizes.append(float(sz))
    if not sizes:
        return None
    return statistics.median(sizes)


def _analyze_page(page: fitz.Page) -> PageStats:
    digital_text = page.get_text("text") or ""
    digital_chars = len([c for c in digital_text if not c.isspace()])
    digital = digital_chars >= 20

    # Render at low DPI just for analysis — cheap.
    pix = page.get_pixmap(matrix=fitz.Matrix(120 / 72, 120 / 72), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        gray = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = img[..., 0]

    return PageStats(
        page_number=page.number + 1,
        digital=digital,
        digital_chars=digital_chars,
        skew_deg=_estimate_skew(gray),
        noise=_estimate_noise(gray),
        contrast=float(gray.std()),
        median_font_pt=_median_font_pt(page),
    )


def _sample_indices(n: int, sample_size: int = 8) -> list[int]:
    """Pick a representative slice: first 3, last 1, plus random middle pages."""
    if n <= sample_size:
        return list(range(n))
    indices = {0, 1, 2, n - 1}
    rng = random.Random(0xC0FFEE)
    while len(indices) < sample_size:
        indices.add(rng.randrange(3, n - 1))
    return sorted(indices)


# --------------------------------------------------------------------------- #
# Decisions
# --------------------------------------------------------------------------- #
def _pick_engines(installed: dict[str, bool], scanned: bool) -> list[str]:
    """Pick OCR engines from whatever's installed. If the doc is mostly digital
    we still keep one cheap engine as a fallback for stray image-only pages."""
    available = [name for name in ENGINE_PRIORITY if installed.get(name, False)]
    if not available:
        return []
    if scanned:
        # Top engine is enough for most files. Keeping it to one keeps runs fast;
        # the user can opt into ensemble in advanced settings.
        return available[:1]
    # Mostly-digital doc: only need a fallback for stray scanned pages, so pick
    # the lightest engine we have (tesseract if present, else top-of-list).
    if "tesseract" in available:
        return ["tesseract"]
    return available[:1]


def _detect_language(sample_text: str) -> Optional[str]:
    if not sample_text or len(sample_text) < 40:
        return None
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
        return detect(sample_text)
    except Exception:
        return None


def analyze(pdf_bytes: bytes) -> AutoAnalysis:
    doc = open_doc(pdf_bytes)
    try:
        n = doc.page_count
        idxs = _sample_indices(n)
        stats = [_analyze_page(doc[i]) for i in idxs]
        # Pull a chunk of digital text for language detection.
        sample_text_parts = []
        for i in idxs:
            t = doc[i].get_text("text") or ""
            if t.strip():
                sample_text_parts.append(t)
                if sum(len(x) for x in sample_text_parts) > 2000:
                    break
        sample_text = "\n".join(sample_text_parts)
    finally:
        doc.close()

    digital_ratio = sum(1 for s in stats if s.digital) / len(stats)
    mostly_digital = digital_ratio >= 0.9
    mostly_scanned = digital_ratio <= 0.1

    # Engine selection from what's actually installed.
    probe = list_available()
    installed = {name: eng.available for name, eng in probe.items()}
    engines = _pick_engines(installed, scanned=not mostly_digital)

    # Language: try langdetect on the digital portion; default to 'en'.
    lang = _detect_language(sample_text) or "en"
    # If the engines we picked don't support that language, fall back to 'en'.
    # (paddleocr / surya / easyocr accept many codes; tesseract uses ISO-639-2
    # and the pipeline maps it for us — so we don't need a hard whitelist here.)

    # DPI: scale up if the page has small fonts or is low contrast.
    median_fonts = [s.median_font_pt for s in stats if s.median_font_pt]
    if mostly_digital:
        # OCR rarely runs — DPI mostly irrelevant. Use 300 as a safe default.
        dpi = 300
    else:
        avg_font = statistics.median(median_fonts) if median_fonts else None
        avg_contrast = statistics.median(s.contrast for s in stats)
        if avg_font is not None and avg_font < 9:
            dpi = 450
        elif avg_contrast < 35:
            # Faded scans benefit from extra resolution before contrast lift.
            dpi = 400
        else:
            dpi = 350

    # Preprocessing decisions.
    median_skew = statistics.median(abs(s.skew_deg) for s in stats)
    median_noise = statistics.median(s.noise for s in stats)
    median_contrast = statistics.median(s.contrast for s in stats)

    # Preprocessing only matters for pages that actually go through OCR. On
    # mostly-digital docs we keep these off so the explanation isn't misleading.
    do_deskew = median_skew > 0.5 and not mostly_digital
    do_denoise = median_noise > 0.4 and not mostly_digital
    do_contrast = median_contrast < 60 and not mostly_digital
    # Adaptive binarisation only helps Tesseract on faded scans.
    do_binarize = (
        engines == ["tesseract"]
        and not mostly_digital
        and median_contrast < 40
    )

    # Force OCR if we picked engines but >0% pages look digital with a possibly
    # corrupt text layer. We keep this off by default — only flip when scanned.
    force_ocr = False

    config = PipelineConfig(
        ocr_engines=engines,
        ocr_lang=lang,
        ocr_dpi=int(dpi),
        force_ocr=force_ocr,
        do_deskew=do_deskew,
        do_denoise=do_denoise,
        do_contrast=do_contrast,
        do_binarize=do_binarize,
        min_chars_per_page=20,
    )

    explanation = _explain(
        digital_ratio=digital_ratio,
        mostly_digital=mostly_digital,
        mostly_scanned=mostly_scanned,
        engines=engines,
        installed=installed,
        lang=lang,
        dpi=dpi,
        do_deskew=do_deskew,
        do_denoise=do_denoise,
        do_contrast=do_contrast,
        do_binarize=do_binarize,
        median_skew=median_skew,
        median_noise=median_noise,
        median_contrast=median_contrast,
    )

    return AutoAnalysis(
        config=config,
        explanation=explanation,
        stats=stats,
        digital_ratio=digital_ratio,
        detected_language=lang,
    )


def _explain(
    *,
    digital_ratio: float,
    mostly_digital: bool,
    mostly_scanned: bool,
    engines: list[str],
    installed: dict[str, bool],
    lang: str,
    dpi: int,
    do_deskew: bool,
    do_denoise: bool,
    do_contrast: bool,
    do_binarize: bool,
    median_skew: float,
    median_noise: float,
    median_contrast: float,
) -> list[str]:
    pct = round(digital_ratio * 100)
    out: list[str] = []

    if mostly_digital:
        out.append(f"PDF is mostly digital ({pct}% of sampled pages have a text layer) "
                   f"— extracting directly with PyMuPDF, OCR only as a fallback.")
    elif mostly_scanned:
        out.append(f"PDF is scanned/image-only ({pct}% of sampled pages have a text layer) "
                   f"— routing every page through OCR.")
    else:
        out.append(f"PDF is mixed ({pct}% digital, {100 - pct}% scanned) — "
                   f"each page is routed individually.")

    if engines:
        eng_str = ", ".join(engines)
        out.append(f"OCR engine: **{eng_str}** (chosen from installed engines).")
    else:
        not_installed = [n for n, ok in installed.items() if not ok]
        if not_installed:
            out.append("No OCR engines are installed — `pip install -r requirements.txt` "
                       "to enable scanned-page OCR. Digital pages will still extract fine.")
        else:
            out.append("No OCR engines selected.")

    out.append(f"Detected language: **{lang}**.")
    out.append(f"Rasterisation DPI: **{dpi}** "
               f"(higher = better OCR on small text, slower).")

    pre_bits = []
    if do_deskew:
        pre_bits.append(f"deskew (median skew {median_skew:.1f}°)")
    if do_denoise:
        pre_bits.append(f"denoise (noise score {median_noise:.2f})")
    if do_contrast:
        pre_bits.append(f"contrast lift (std {median_contrast:.0f})")
    if do_binarize:
        pre_bits.append("adaptive binarisation (Tesseract on faded scan)")
    if pre_bits:
        out.append("Preprocessing: " + ", ".join(pre_bits) + ".")
    else:
        out.append("Preprocessing: none needed — the scans look clean.")

    return out
