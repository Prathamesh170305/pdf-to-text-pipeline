"""Streamlit UI for the PDF→text pipeline.

Run with:
    streamlit run app.py

Default flow is fully automatic: upload a PDF, the pipeline analyses it,
picks settings for you, and runs. Advanced overrides are tucked behind
an expander for power users.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import streamlit as st

from auto import analyze
from ocr_engines import list_available
from pipeline import PipelineConfig, run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

st.set_page_config(
    page_title="PDF → Text Pipeline",
    page_icon="📄",
    layout="wide",
)

st.title("📄 PDF → Text Pipeline")
st.markdown(
    "Upload a PDF — digital, scanned, or mixed — and get clean text back. "
    "The pipeline auto-detects what each page needs (text-layer extraction "
    "vs. OCR), picks the right engine and preprocessing, and runs it."
)

uploaded = st.file_uploader(
    "Upload a PDF (max 500 MB)",
    type=["pdf"],
    accept_multiple_files=False,
)

if uploaded is None:
    st.info("Waiting for a PDF…")
    st.stop()

pdf_bytes = uploaded.read()
size_mb = len(pdf_bytes) / (1024 * 1024)
st.success(f"Loaded **{uploaded.name}** ({size_mb:,.1f} MB).")

# --------------------------------------------------------------------------- #
# Auto-analysis
# --------------------------------------------------------------------------- #
with st.spinner("Analysing PDF to choose the best settings…"):
    analysis = analyze(pdf_bytes)

st.subheader("🤖 Auto-selected settings")
for line in analysis.explanation:
    st.markdown(f"- {line}")

# --------------------------------------------------------------------------- #
# Advanced overrides (hidden by default)
# --------------------------------------------------------------------------- #
config = analysis.config

with st.expander("⚙️ Advanced — override the auto-picked settings", expanded=False):
    st.caption("Leave these alone if you don't know what they do. The auto choices above are usually right.")

    engines_probe = list_available()
    st.markdown("**OCR engines**")
    selected: list[str] = []
    for name, eng in engines_probe.items():
        disabled = not eng.available
        help_text = eng.unavailable_reason if disabled else None
        default = (name in config.ocr_engines) and not disabled
        if st.checkbox(name, value=default, disabled=disabled, help=help_text, key=f"engine_{name}"):
            selected.append(name)

    lang = st.selectbox(
        "OCR language",
        options=["en", "fr", "de", "es", "it", "pt", "nl", "ru", "ja", "ko", "zh", "ar", "hi"],
        index=max(0, ["en", "fr", "de", "es", "it", "pt", "nl", "ru", "ja", "ko", "zh", "ar", "hi"].index(config.ocr_lang)
                  if config.ocr_lang in ["en", "fr", "de", "es", "it", "pt", "nl", "ru", "ja", "ko", "zh", "ar", "hi"] else 0),
    )
    dpi = st.slider("Rasterisation DPI", 150, 600, value=config.ocr_dpi, step=50)
    force_ocr = st.checkbox("Force OCR on every page", value=config.force_ocr)
    do_deskew = st.checkbox("Deskew", value=config.do_deskew)
    do_denoise = st.checkbox("Denoise", value=config.do_denoise)
    do_contrast = st.checkbox("Enhance contrast (CLAHE)", value=config.do_contrast)
    do_binarize = st.checkbox("Adaptive binarisation", value=config.do_binarize)

    if st.checkbox("Use these overrides instead of auto", value=False):
        config = PipelineConfig(
            ocr_engines=selected,
            ocr_lang=lang,
            ocr_dpi=int(dpi),
            force_ocr=force_ocr,
            do_deskew=do_deskew,
            do_denoise=do_denoise,
            do_contrast=do_contrast,
            do_binarize=do_binarize,
        )

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
run_btn = st.button("▶️ Run pipeline", type="primary", use_container_width=True)

if not run_btn:
    st.stop()

progress = st.progress(0.0, text="Starting…")
status = st.empty()


def _cb(current: int, total: int, msg: str) -> None:
    progress.progress(current / total, text=f"Processing {msg}")
    status.write(f"⏱ {msg}")


with st.spinner("Running pipeline — first OCR call may download model weights…"):
    started = time.time()
    result = run_pipeline(pdf_bytes, config, progress_cb=_cb)
    elapsed = time.time() - started

progress.progress(1.0, text="Done")
status.write(f"✅ Finished {result.total_pages} pages in {elapsed:.1f}s")

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
col1, col2, col3, col4 = st.columns(4)
col1.metric("Pages", result.total_pages)
digital_pages = sum(1 for p in result.pages if p.source in ("pymupdf", "pdfplumber"))
col2.metric("Digital pages", digital_pages)
col3.metric("OCR pages", result.total_pages - digital_pages)
avg_conf = sum(p.confidence for p in result.pages) / max(1, len(result.pages))
col4.metric("Avg confidence", f"{avg_conf:.2f}")

stem = Path(uploaded.name).stem
plain_txt = result.text_plain
annotated_txt = result.text

dl1, dl2 = st.columns(2)
dl1.download_button(
    "⬇️ Download plain .txt",
    data=plain_txt.encode("utf-8"),
    file_name=f"{stem}.txt",
    mime="text/plain",
    use_container_width=True,
)
dl2.download_button(
    "⬇️ Download annotated .txt (page banners + sources)",
    data=annotated_txt.encode("utf-8"),
    file_name=f"{stem}.annotated.txt",
    mime="text/plain",
    use_container_width=True,
)

tab_text, tab_pages, tab_table = st.tabs(["📝 Text", "📑 Per-page", "📊 Table"])

with tab_text:
    st.text_area(
        "Extracted text",
        value=plain_txt,
        height=600,
        label_visibility="collapsed",
    )

with tab_pages:
    for p in result.pages:
        with st.expander(
            f"Page {p.page_number} — {p.source} · conf {p.confidence:.2f} · {p.duration_s:.1f}s",
            expanded=False,
        ):
            st.text_area(
                f"text_p{p.page_number}",
                value=p.text,
                height=300,
                label_visibility="collapsed",
            )
            if p.candidates:
                st.caption("Per-engine OCR candidates:")
                for eng_name, cand in p.candidates.items():
                    with st.expander(
                        f"{eng_name} — conf {cand.confidence:.2f} · {len(cand.text)} chars"
                    ):
                        st.text(cand.text)

with tab_table:
    st.dataframe(
        [
            {
                "page": p.page_number,
                "source": p.source,
                "confidence": round(p.confidence, 3),
                "chars": len(p.text),
                "duration_s": round(p.duration_s, 2),
            }
            for p in result.pages
        ],
        use_container_width=True,
        hide_index=True,
    )
