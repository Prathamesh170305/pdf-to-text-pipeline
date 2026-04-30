"""Command-line wrapper, useful for batch jobs and CI.

Examples:
    python cli.py input.pdf -o out.txt --engines paddleocr surya
    python cli.py scanned.pdf --force-ocr --engines tesseract easyocr paddleocr
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline import PipelineConfig, run_pipeline


def main() -> int:
    p = argparse.ArgumentParser(description="PDF → text pipeline")
    p.add_argument("pdf", type=Path, help="Path to input PDF")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Output .txt path (default: <pdf-stem>.txt)")
    p.add_argument("--engines", nargs="+",
                   default=["paddleocr"],
                   help="OCR engines to run for scanned pages")
    p.add_argument("--lang", default="en", help="OCR language (ISO 639-1)")
    p.add_argument("--dpi", type=int, default=300, help="Rasterisation DPI")
    p.add_argument("--force-ocr", action="store_true",
                   help="Run OCR even for pages that already have a text layer")
    p.add_argument("--annotated", action="store_true",
                   help="Write per-page banners + source/conf instead of plain text")
    p.add_argument("--no-deskew", action="store_true")
    p.add_argument("--no-denoise", action="store_true")
    p.add_argument("--no-contrast", action="store_true")
    p.add_argument("--binarize", action="store_true")
    args = p.parse_args()

    if not args.pdf.exists():
        print(f"error: {args.pdf} not found", file=sys.stderr)
        return 2

    pdf_bytes = args.pdf.read_bytes()
    config = PipelineConfig(
        ocr_engines=args.engines,
        ocr_lang=args.lang,
        ocr_dpi=args.dpi,
        force_ocr=args.force_ocr,
        do_deskew=not args.no_deskew,
        do_denoise=not args.no_denoise,
        do_contrast=not args.no_contrast,
        do_binarize=args.binarize,
    )

    def _cb(cur, total, msg):
        print(f"[{cur}/{total}] {msg}", file=sys.stderr)

    result = run_pipeline(pdf_bytes, config, progress_cb=_cb)
    out_path = args.output or args.pdf.with_suffix(".txt")
    out_path.write_text(
        result.text if args.annotated else result.text_plain,
        encoding="utf-8",
    )
    print(f"wrote {out_path} ({len(result.pages)} pages, "
          f"{result.total_duration_s:.1f}s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
