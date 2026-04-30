"""Pluggable OCR engines.

Every engine implements the same `OCREngine` protocol: take a PIL image,
return `(text, confidence_0_to_1)`. Heavy models are loaded lazily on first
use and cached on the engine instance, so importing this module is cheap.

Engines, ordered roughly by speed (fast → slow):
    tesseract  — classic, fast on CPU; weaker on noisy scans.
    easyocr    — CRAFT detector + CRNN; multilingual, GPU-friendly.
    paddleocr  — PP-OCRv4; current SOTA on many printed benchmarks.
    doctr      — Mindee end-to-end; great structured documents.
    surya      — SOTA layout + reading-order, ~90 languages.
    trocr      — Microsoft transformer; excellent on handwriting, slow.
"""
from __future__ import annotations

import io
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    text: str
    confidence: float  # 0..1; engines that don't expose confidence return a heuristic


class OCREngine(ABC):
    name: str = "base"
    # If the engine's heavy deps fail to import we mark it unavailable but keep
    # the class around so the UI can show why it's disabled.
    available: bool = True
    unavailable_reason: Optional[str] = None

    @abstractmethod
    def _run(self, image: Image.Image) -> OCRResult: ...

    def __call__(self, image: Image.Image) -> OCRResult:
        if not self.available:
            return OCRResult("", 0.0)
        try:
            return self._run(image)
        except Exception as e:
            logger.exception("OCR engine %s failed: %s", self.name, e)
            return OCRResult("", 0.0)


# --------------------------------------------------------------------------- #
# Tesseract
# --------------------------------------------------------------------------- #
class TesseractEngine(OCREngine):
    name = "tesseract"

    def __init__(self, lang: str = "eng"):
        self.lang = lang
        try:
            import pytesseract  # noqa: F401
            self._pyt = pytesseract
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"pytesseract not importable: {e}"

    def _run(self, image: Image.Image) -> OCRResult:
        # image_to_data exposes per-token confidences so we can return a
        # meaningful aggregate rather than a hard-coded 1.0.
        data = self._pyt.image_to_data(
            image, lang=self.lang, output_type=self._pyt.Output.DICT,
            config="--oem 1 --psm 3",  # LSTM engine, automatic page segmentation
        )
        words, confs = [], []
        for w, c in zip(data["text"], data["conf"]):
            if w and w.strip():
                words.append(w)
                try:
                    confs.append(float(c))
                except (TypeError, ValueError):
                    pass
        text = " ".join(words)
        # Tesseract conf is 0..100, with -1 meaning "no confidence". Drop those.
        kept = [c for c in confs if c >= 0]
        confidence = (sum(kept) / len(kept) / 100.0) if kept else 0.0
        return OCRResult(text=text, confidence=confidence)


# --------------------------------------------------------------------------- #
# EasyOCR
# --------------------------------------------------------------------------- #
class EasyOCREngine(OCREngine):
    name = "easyocr"

    def __init__(self, langs: tuple[str, ...] = ("en",), gpu: bool = False):
        self.langs = list(langs)
        self.gpu = gpu
        self._reader = None
        try:
            import easyocr  # noqa: F401
            self._easyocr = easyocr
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"easyocr not importable: {e}"

    def _ensure(self):
        if self._reader is None:
            # First call downloads model weights to ~/.EasyOCR/.
            self._reader = self._easyocr.Reader(self.langs, gpu=self.gpu, verbose=False)

    def _run(self, image: Image.Image) -> OCRResult:
        self._ensure()
        arr = np.array(image.convert("RGB"))
        results = self._reader.readtext(arr, detail=1, paragraph=False)
        # results: list of (bbox, text, confidence)
        if not results:
            return OCRResult("", 0.0)
        # Sort top-to-bottom, left-to-right by bbox centroid for reading order.
        def centroid(bbox):
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            return (sum(ys) / 4, sum(xs) / 4)
        results.sort(key=lambda r: centroid(r[0]))
        text = " ".join(r[1] for r in results)
        confidence = float(np.mean([r[2] for r in results]))
        return OCRResult(text=text, confidence=confidence)


# --------------------------------------------------------------------------- #
# PaddleOCR (PP-OCRv4)
# --------------------------------------------------------------------------- #
class PaddleOCREngine(OCREngine):
    name = "paddleocr"

    def __init__(self, lang: str = "en", use_gpu: bool = False):
        self.lang = lang
        self.use_gpu = use_gpu
        self._ocr = None
        try:
            import paddleocr  # noqa: F401
            self._paddle = paddleocr
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"paddleocr not importable: {e}"

    def _ensure(self):
        if self._ocr is None:
            self._ocr = self._paddle.PaddleOCR(
                use_angle_cls=True, lang=self.lang, use_gpu=self.use_gpu,
                show_log=False,
            )

    def _run(self, image: Image.Image) -> OCRResult:
        self._ensure()
        arr = np.array(image.convert("RGB"))
        result = self._ocr.ocr(arr, cls=True)
        # PaddleOCR returns [[(bbox, (text, conf)), ...]] for the (single) image.
        if not result or not result[0]:
            return OCRResult("", 0.0)
        lines = result[0]
        # Sort top-to-bottom by mean y of bbox.
        lines.sort(key=lambda r: sum(p[1] for p in r[0]) / 4)
        text = "\n".join(r[1][0] for r in lines)
        confidence = float(np.mean([r[1][1] for r in lines]))
        return OCRResult(text=text, confidence=confidence)


# --------------------------------------------------------------------------- #
# docTR (Mindee)
# --------------------------------------------------------------------------- #
class DocTREngine(OCREngine):
    name = "doctr"

    def __init__(self):
        self._model = None
        try:
            from doctr.models import ocr_predictor  # noqa: F401
            from doctr.io import DocumentFile  # noqa: F401
            self._ocr_predictor = ocr_predictor
            self._DocumentFile = DocumentFile
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"python-doctr not importable: {e}"

    def _ensure(self):
        if self._model is None:
            # db_resnet50 (detection) + crnn_vgg16_bn (recognition) is a strong
            # default; pretrained=True downloads weights on first call.
            self._model = self._ocr_predictor(
                det_arch="db_resnet50",
                reco_arch="crnn_vgg16_bn",
                pretrained=True,
                assume_straight_pages=True,
            )

    def _run(self, image: Image.Image) -> OCRResult:
        self._ensure()
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        doc = self._DocumentFile.from_images([buf.getvalue()])
        out = self._model(doc)
        lines, confs = [], []
        for page in out.pages:
            for block in page.blocks:
                for line in block.lines:
                    words = [w.value for w in line.words]
                    if not words:
                        continue
                    lines.append(" ".join(words))
                    confs.extend(w.confidence for w in line.words)
        text = "\n".join(lines)
        confidence = float(np.mean(confs)) if confs else 0.0
        return OCRResult(text=text, confidence=confidence)


# --------------------------------------------------------------------------- #
# Surya
# --------------------------------------------------------------------------- #
class SuryaEngine(OCREngine):
    name = "surya"

    def __init__(self, langs: tuple[str, ...] = ("en",)):
        self.langs = list(langs)
        self._rec_model = None
        self._rec_proc = None
        self._det_model = None
        self._det_proc = None
        try:
            from surya.ocr import run_ocr  # noqa: F401
            from surya.model.detection.model import (
                load_model as load_det,
                load_processor as load_det_proc,
            )
            from surya.model.recognition.model import load_model as load_rec
            from surya.model.recognition.processor import load_processor as load_rec_proc

            self._run_ocr = run_ocr
            self._load_det = load_det
            self._load_det_proc = load_det_proc
            self._load_rec = load_rec
            self._load_rec_proc = load_rec_proc
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"surya-ocr not importable: {e}"

    def _ensure(self):
        if self._rec_model is None:
            self._det_model = self._load_det()
            self._det_proc = self._load_det_proc()
            self._rec_model = self._load_rec()
            self._rec_proc = self._load_rec_proc()

    def _run(self, image: Image.Image) -> OCRResult:
        self._ensure()
        predictions = self._run_ocr(
            [image.convert("RGB")], [self.langs],
            self._det_model, self._det_proc,
            self._rec_model, self._rec_proc,
        )
        if not predictions:
            return OCRResult("", 0.0)
        page = predictions[0]
        # Surya already returns lines in reading order.
        lines = [ln.text for ln in page.text_lines if ln.text]
        confs = [ln.confidence for ln in page.text_lines if ln.confidence is not None]
        return OCRResult(
            text="\n".join(lines),
            confidence=float(np.mean(confs)) if confs else 0.0,
        )


# --------------------------------------------------------------------------- #
# TrOCR (Microsoft)
# --------------------------------------------------------------------------- #
class TrOCREngine(OCREngine):
    """TrOCR is a single-line-image model — for full pages we run a detector
    (EasyOCR's CRAFT) to get crops, then feed each crop to TrOCR. This is
    accurate, especially on handwriting, but the slowest engine here."""
    name = "trocr"

    def __init__(self, model_name: str = "microsoft/trocr-base-printed"):
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._detector = None
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # noqa: F401
            import torch  # noqa: F401
            self._TrOCRProcessor = TrOCRProcessor
            self._VisionEncoderDecoderModel = VisionEncoderDecoderModel
            self._torch = torch
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"transformers/torch not importable: {e}"

    def _ensure(self):
        if self._model is None:
            self._processor = self._TrOCRProcessor.from_pretrained(self.model_name)
            self._model = self._VisionEncoderDecoderModel.from_pretrained(self.model_name)
            self._model.eval()
            # Reuse EasyOCR purely as a text-line detector.
            import easyocr
            self._detector = easyocr.Reader(["en"], gpu=False, verbose=False)

    def _run(self, image: Image.Image) -> OCRResult:
        self._ensure()
        arr = np.array(image.convert("RGB"))
        boxes = self._detector.detect(arr)[0][0]  # horizontal boxes
        if not boxes:
            # Fallback: feed the whole page (works for single-line images).
            crops = [image]
            ordered_boxes = [(0, 0, image.width, image.height)]
        else:
            crops, ordered_boxes = [], []
            for b in boxes:
                x_min, x_max, y_min, y_max = b
                x_min, y_min = max(0, int(x_min)), max(0, int(y_min))
                x_max = min(image.width, int(x_max))
                y_max = min(image.height, int(y_max))
                if x_max <= x_min or y_max <= y_min:
                    continue
                crops.append(image.crop((x_min, y_min, x_max, y_max)))
                ordered_boxes.append((x_min, y_min, x_max, y_max))
            order = sorted(range(len(ordered_boxes)),
                           key=lambda i: (ordered_boxes[i][1], ordered_boxes[i][0]))
            crops = [crops[i] for i in order]

        lines: list[str] = []
        with self._torch.no_grad():
            for crop in crops:
                pixel_values = self._processor(
                    images=crop.convert("RGB"), return_tensors="pt"
                ).pixel_values
                ids = self._model.generate(pixel_values, max_length=256)
                lines.append(self._processor.batch_decode(ids, skip_special_tokens=True)[0])
        # TrOCR doesn't expose a per-token confidence; report a static high
        # prior since the model is strong but cap so ensemble can override.
        return OCRResult(text="\n".join(lines), confidence=0.85 if lines else 0.0)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
ENGINE_CLASSES: dict[str, type[OCREngine]] = {
    "tesseract": TesseractEngine,
    "easyocr": EasyOCREngine,
    "paddleocr": PaddleOCREngine,
    "doctr": DocTREngine,
    "surya": SuryaEngine,
    "trocr": TrOCREngine,
}


def build_engine(name: str, **kwargs) -> OCREngine:
    cls = ENGINE_CLASSES[name]
    try:
        return cls(**kwargs)
    except BaseException as e:  # noqa: BLE001 — engine probing must never crash the app
        inst = cls.__new__(cls)
        inst.available = False
        inst.unavailable_reason = f"constructor failed: {e}"
        inst.name = name
        return inst


def list_available() -> dict[str, OCREngine]:
    """Instantiate every engine to probe availability without loading weights.

    Some broken installs (e.g. NumPy 1.x/2.x ABI mismatches in C extensions)
    raise non-Exception errors during import, so we catch BaseException here:
    the whole point of this function is to *report* breakage, not propagate it.
    """
    out = {}
    for name, cls in ENGINE_CLASSES.items():
        try:
            out[name] = cls()
        except BaseException as e:  # noqa: BLE001
            inst = cls.__new__(cls)
            inst.available = False
            inst.unavailable_reason = f"constructor failed: {e}"
            inst.name = name
            out[name] = inst
    return out
