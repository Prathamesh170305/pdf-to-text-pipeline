"""Image preprocessing for OCR.

The single biggest lever on OCR accuracy after engine choice is the input image:
deskew, denoise, contrast and binarisation. Engines like Tesseract benefit
heavily; deep-learning engines (PaddleOCR, EasyOCR, Surya) are more robust but
still gain a few points of accuracy from clean inputs.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def pil_to_cv(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def deskew(gray: np.ndarray) -> np.ndarray:
    """Estimate skew via minAreaRect over thresholded ink and rotate to 0°."""
    # Invert so ink is white on black for connected-component detection.
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if coords.size == 0:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    # cv2.minAreaRect returns angle in [-90, 0); normalise to ~0.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.3:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=15,
    )


def preprocess(
    img: Image.Image,
    *,
    do_deskew: bool = True,
    do_denoise: bool = True,
    do_contrast: bool = True,
    do_binarize: bool = False,  # most DL OCR engines prefer grayscale, not binary
) -> Image.Image:
    cv = pil_to_cv(img)
    gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
    if do_denoise:
        gray = denoise(gray)
    if do_contrast:
        gray = enhance_contrast(gray)
    if do_deskew:
        gray = deskew(gray)
    if do_binarize:
        gray = adaptive_binarize(gray)
    return cv_to_pil(gray)
