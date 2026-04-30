"""End-to-end PDF→text pipeline.

Strategy:
    1. Open the PDF with PyMuPDF.
    2. For each page, decide if it's *digital* (has an extractable text layer)
       or *scanned* (image-only / very little text).
    3. Digital pages: extract with PyMuPDF; if the result looks broken
       (very few characters relative to page size), retry with pdfplumber, and
       fall back to OCR if that also fails.
    4. Scanned pages: rasterise to high-DPI image, preprocess, run one or more
       OCR engines, optionally ensemble (pick the result with highest
       confidence × length-sanity score).
    5. Stream progress + per-page results so the UI stays responsive.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from PIL import Image

from extractors import (
    PageText,
    extract_pdfplumber,
    extract_pymupdf,
    open_doc,
    page_has_text,
    render_page_image,
)
from ocr_engines import OCREngine, OCRResult, build_engine
from preprocessing import preprocess

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    ocr_engines: list[str] = field(default_factory=lambda: ["paddleocr"])
    ocr_lang: str = "en"
    ocr_dpi: int = 300
    # If digital extraction yields fewer than this many non-whitespace chars
    # per page, retry with pdfplumber and then OCR.
    min_chars_per_page: int = 20
    # Always force OCR even if a text layer exists (useful for poor-quality
    # OCR'd PDFs that have garbage text layers).
    force_ocr: bool = False
    # Image preprocessing toggles.
    do_deskew: bool = True
    do_denoise: bool = True
    do_contrast: bool = True
    do_binarize: bool = False
    # Ensemble strategy: "best" picks the highest-scoring engine per page,
    # "vote" combines via majority on token level (slower, marginal gain).
    ensemble: str = "best"


@dataclass
class PageOutcome:
    page_number: int
    text: str
    source: str
    confidence: float
    duration_s: float
    candidates: dict[str, OCRResult] = field(default_factory=dict)


@dataclass
class PipelineResult:
    pages: list[PageOutcome]
    total_pages: int
    total_duration_s: float

    @property
    def text(self) -> str:
        # Page-break separator keeps the structure visible without injecting
        # markup that would corrupt downstream tooling.
        sep = "\n\n" + ("-" * 80) + "\n\n"
        return sep.join(
            f"[Page {p.page_number} | {p.source} | conf={p.confidence:.2f}]\n{p.text}"
            for p in self.pages
        )

    @property
    def text_plain(self) -> str:
        """Same content, no per-page banner — for clean .txt download."""
        return "\n\n".join(p.text for p in self.pages)


def _score(result: OCRResult) -> float:
    """Combine confidence with a length-sanity factor so an empty 1.0-confidence
    result doesn't beat a long 0.7-confidence one."""
    length_factor = min(1.0, len(result.text) / 200.0)
    return result.confidence * (0.5 + 0.5 * length_factor)


def _ensemble_best(candidates: dict[str, OCRResult]) -> tuple[str, OCRResult]:
    if not candidates:
        return "", OCRResult("", 0.0)
    name = max(candidates, key=lambda k: _score(candidates[k]))
    return name, candidates[name]


def run_pipeline(
    pdf_bytes: bytes,
    config: PipelineConfig,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> PipelineResult:
    """Run the pipeline and return per-page outcomes plus aggregate text.

    progress_cb(current_page, total_pages, status_message) is called after each
    page completes; pass it from Streamlit to drive the progress bar.
    """
    started = time.time()

    # Build OCR engines once; weights load lazily on first use per engine.
    engines: list[OCREngine] = []
    for name in config.ocr_engines:
        try:
            eng = build_engine(name, **_engine_kwargs(name, config))
            if eng.available:
                engines.append(eng)
            else:
                logger.warning("Skipping unavailable engine %s: %s",
                               name, eng.unavailable_reason)
        except Exception as e:
            logger.exception("Failed to build engine %s: %s", name, e)

    doc = open_doc(pdf_bytes)
    total = doc.page_count
    outcomes: list[PageOutcome] = []

    try:
        for i, page in enumerate(doc):
            t0 = time.time()
            page_num = i + 1
            text, source, confidence = "", "", 0.0
            candidates: dict[str, OCRResult] = {}

            digital = (not config.force_ocr) and page_has_text(
                page, min_chars=config.min_chars_per_page
            )

            if digital:
                text = extract_pymupdf(page).strip()
                source, confidence = "pymupdf", 1.0
                if len(text) < config.min_chars_per_page:
                    # PyMuPDF came back nearly empty despite the heuristic
                    # passing — try pdfplumber for tables / odd layouts.
                    try:
                        plumber_text = extract_pdfplumber(pdf_bytes, i).strip()
                        if len(plumber_text) > len(text):
                            text, source = plumber_text, "pdfplumber"
                    except Exception as e:
                        logger.warning("pdfplumber failed on page %d: %s", page_num, e)

            if not digital or len(text) < config.min_chars_per_page:
                # OCR path.
                if not engines:
                    logger.warning("Page %d needs OCR but no engines are available.",
                                   page_num)
                else:
                    img = render_page_image(page, dpi=config.ocr_dpi)
                    pre = preprocess(
                        img,
                        do_deskew=config.do_deskew,
                        do_denoise=config.do_denoise,
                        do_contrast=config.do_contrast,
                        do_binarize=config.do_binarize,
                    )
                    for eng in engines:
                        result = eng(pre)
                        candidates[eng.name] = result
                    name, best = _ensemble_best(candidates)
                    text = best.text
                    source = f"ocr:{name}"
                    confidence = best.confidence

            outcomes.append(PageOutcome(
                page_number=page_num,
                text=text,
                source=source or "empty",
                confidence=confidence,
                duration_s=time.time() - t0,
                candidates=candidates,
            ))

            if progress_cb:
                progress_cb(page_num, total, f"page {page_num}/{total} → {source}")
    finally:
        doc.close()

    return PipelineResult(
        pages=outcomes,
        total_pages=total,
        total_duration_s=time.time() - started,
    )


def _engine_kwargs(name: str, config: PipelineConfig) -> dict:
    """Map the user-facing language string to whatever each engine wants."""
    if name == "tesseract":
        return {"lang": _to_tesseract_lang(config.ocr_lang)}
    if name == "easyocr":
        return {"langs": (config.ocr_lang,)}
    if name == "paddleocr":
        return {"lang": config.ocr_lang}
    if name == "surya":
        return {"langs": (config.ocr_lang,)}
    return {}


def _to_tesseract_lang(code: str) -> str:
    # Most callers will pass ISO-639-1 ("en"); Tesseract uses ISO-639-2 ("eng").
    mapping = {
        "en": "eng", "fr": "fra", "de": "deu", "es": "spa", "it": "ita",
        "pt": "por", "nl": "nld", "ru": "rus", "ja": "jpn", "ko": "kor",
        "zh": "chi_sim", "ar": "ara", "hi": "hin",
    }
    return mapping.get(code, code)
