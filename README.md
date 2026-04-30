# PDF → Text Pipeline

A robust pipeline that converts **any** PDF — digital, scanned, mixed, image-heavy — into clean text. Each page is routed to the best extractor:

- **Digital pages** → [PyMuPDF](https://pymupdf.readthedocs.io/) (fast, accurate reading order). Falls back to **pdfplumber** if PyMuPDF returns garbage or the page has tables.
- **Scanned / image-only pages** → an ensemble of OCR engines, with the highest-scoring result winning per page:
  - **Tesseract** (LSTM, fast on CPU)
  - **EasyOCR** (CRAFT + CRNN, multilingual)
  - **PaddleOCR PP-OCRv4** (current SOTA on many printed benchmarks — default)
  - **docTR** (Mindee end-to-end)
  - **Surya** (SOTA layout + reading order, ~90 languages)
  - **TrOCR** (Microsoft transformer; best for handwriting)

Image preprocessing (deskew, denoise, CLAHE contrast, optional adaptive binarisation) runs before OCR.

## Layout

```
pipeline.py        # orchestrator: per-page routing + ensemble scoring
extractors.py      # digital extraction (PyMuPDF + pdfplumber)
ocr_engines.py     # six OCR engines behind a single OCREngine interface
preprocessing.py   # deskew / denoise / CLAHE / binarise
app.py             # Streamlit UI
cli.py             # batch CLI
requirements.txt
```

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate          # Windows
# . .venv/bin/activate            # macOS/Linux

pip install -r requirements.txt
```

**Tesseract binary** (only needed if you check the `tesseract` engine):
- Windows: install from <https://github.com/UB-Mannheim/tesseract/wiki> and ensure `tesseract.exe` is on `PATH`.
- macOS: `brew install tesseract`
- Linux: `apt install tesseract-ocr`

**Poppler** (for `pdf2image`, only used by some engines indirectly): same idea — install from the package manager and add to PATH on Windows.

GPU is optional. To enable CUDA, replace `paddlepaddle` with `paddlepaddle-gpu` and install a matching `torch` build from the [PyTorch site](https://pytorch.org/get-started/locally/), then flip `gpu=True` in the engine constructors.

## Run the UI

```bash
streamlit run app.py
```

Upload a PDF, choose engines and language, click **Run pipeline**. The first OCR call downloads model weights (50 MB – 1 GB depending on engines), so be patient on the first page.

## Run the CLI

```bash
python cli.py input.pdf -o out.txt --engines paddleocr surya
python cli.py scanned.pdf --force-ocr --engines tesseract easyocr paddleocr
python cli.py multi-lang.pdf --engines surya --lang fr
```

## How routing works

For each page:
1. **Digital test** — PyMuPDF extracts text; if it returns at least `min_chars_per_page` non-whitespace characters (default 20) we trust the text layer.
2. **PyMuPDF underperforms** → pdfplumber retry (better on tables / multi-column).
3. **Still empty, or `--force-ocr`** → render the page at the chosen DPI, preprocess, run every selected OCR engine, and pick the winner via `confidence × length-sanity`.

Per-page outcome includes `source` (`pymupdf`, `pdfplumber`, or `ocr:<engine>`), confidence, and timing. The Streamlit UI shows a per-engine breakdown so you can see why a particular engine won.

## Tuning notes

- **DPI 300** is the sweet spot. Bump to 400–500 only for very small fonts; you'll pay a real time cost.
- **Adaptive binarisation** helps Tesseract on faded scans but usually *hurts* deep-learning engines — leave it off unless you're Tesseract-only.
- **Force OCR** is a release valve for PDFs that have a corrupt text layer (badly OCR'd in the past). PyMuPDF will happily extract that garbage; flipping this forces a clean re-OCR.
- For **handwriting**, select `trocr` (use `microsoft/trocr-base-handwritten` by editing `TrOCREngine.__init__`).
- For **tables**, the digital path already exports them as TSV via pdfplumber. For OCR'd tables, `paddleocr` with structure recognition is strongest — extending this pipeline to use `PPStructure` is a clean next step.
"# pdf-to-text-pipeline" 
