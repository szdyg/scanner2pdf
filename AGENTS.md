# Repository Guidelines

## Project Overview

`scanner2pdf` is a Python CLI that rebuilds scanned PDFs into searchable, selectable PDFs using PaddleOCR-VL and PyMuPDF. It re-typesets text as vector content, rebuilds HTML tables when possible, pastes figures/formulas/seals back as crops, redraws detected horizontal rules, and migrates or generates bookmarks.

The root `scanner2pdf.py` is a thin compatibility launcher. Application code lives in the `scanner2pdf/` package, separated by CLI orchestration, OCR, cache, fonts, text processing, imaging, layout, PDF building, and outlines. Setup/usage documentation and dependency configuration live at the root. There is no package build step.

## Architecture & Data Flow

1. **CLI setup — `main()` in `scanner2pdf/cli.py`**: parses arguments, selects zero-based page indices with `utils.parse_pages()`, and derives defaults:
   - output: `<input_stem>_hd.pdf`
   - work directory: `<output_stem>_work/`
2. **OCR — `run_ocr()` in `scanner2pdf/ocr.py`**: renders selected pages to RGB at `--dpi`, runs `PaddleOCRVL` one page at a time, and normalizes results through `parse_result()` into `label`/`bbox`/`text` blocks. Paddle is imported lazily so build-only runs do not import it.
3. **Page cache — `scanner2pdf/cache.py`**: each page is written as UTF-8 JSON to `<work>/pages/pNNNNN.json` via a temporary file and atomic replace. Records contain `page`, `dpi`, `img_w`, `img_h`, `pipeline`, and `blocks`; failed pages may also contain `error`.
4. **Rebuild — `run_build()` / `build_page()` in `scanner2pdf/build.py`**: reads the cache through `cache.load_page()`, renders a grayscale analysis image at the cached DPI, and converts cached image pixels to PDF points using `img_w`/`img_h` and the original page dimensions. Text goes through `text.clean_text()`, `imaging.line_runs()`, `layout.layout_text_block()`, and `layout.draw_layout()`; non-text labels go through `imaging.insert_crop()`; tables try `insert_table()` and fall back to crops.
5. **Document finalization — `scanner2pdf/build.py` and `scanner2pdf/outline.py`**: original bookmarks are remapped for selected pages, or generated from title blocks when no usable outline exists. Metadata is retained selectively, fonts are subsetted best-effort, and the new PDF is saved with compression.

`Face`, `Stack`, and `Fonts` in `scanner2pdf/fonts.py` encapsulate font discovery (system and Windows per-user font directories; `.ttc`/`.otc` collections are reduced to their simplified-Chinese sub-font when face 0 is not), per-character font selection, glyph-width caching, and HTML-table font archives. `TextLayout` in `scanner2pdf/layout.py` is the intermediate representation for positioned text lines. The implementation is synchronous and procedural; there is no async framework, dependency-injection container, or external state store.

## Key Directories

| Path | Purpose |
| --- | --- |
| `<output_stem>_work/pages/` | Resumable per-page OCR JSON; filenames are one-based, while internal page indices are zero-based. |
| `<output_stem>_work/fonts/` | TTF/OTF files copied for PyMuPDF HTML table rendering and `@font-face` CSS, plus simplified-Chinese sub-fonts extracted from `.ttc`/`.otc` collections. |
| `test_hd_work/` | Local generated example of the work directory, not source code or a portable test fixture. |

No `src/`, `tests/`, or `scripts/` tree currently exists. Avoid introducing packaging or framework structure for small changes.

## Development Commands

Documented setup uses PowerShell, Conda, and Python 3.12:

```powershell
conda create -n scanner2pdf python=3.12
conda activate scanner2pdf
pip install -r requirements.txt
python -c "import paddle; print(paddle.device.is_compiled_with_cuda(), paddle.device.get_device())"
```

The GPU check should print `True` and `gpu:0`. Run the CLI directly from the repository root:

```powershell
python scanner2pdf.py -h
python scanner2pdf.py input.pdf -o output.pdf --device gpu:0
python scanner2pdf.py input.pdf --pages 1-20,100 --debug-boxes
python scanner2pdf.py input.pdf --stage ocr    # populate cache only
python scanner2pdf.py input.pdf --stage build  # rebuild from existing cache
```

The output path must differ from the input PDF; the CLI exits with an error when they resolve to the same file, and exits before any work if an existing output file cannot be opened for writing (e.g. locked by a PDF viewer). If saving still fails after the rebuild, the PDF is written to `<output_stem>_<timestamp>.pdf` instead. `--pages` limits both processing and the generated PDF: the output contains only the selected pages with bookmarks remapped to their new page numbers, not a full document with those pages replaced.

Use the same `-o` and `--work-dir` values across separate OCR and build invocations; otherwise their default work directories may differ. If Hugging Face is unreachable, set `$env:PADDLE_PDX_MODEL_SOURCE = "bos"` before the first run as documented in both `README.md` and `requirements.txt`. PaddleX models download to `~/.paddlex/official_models`.

## Code Conventions & Common Patterns

- Follow the existing four-space indentation, `snake_case` functions, `PascalCase` classes, and `UPPER_SNAKE_CASE` constants. Use `pathlib.Path`, built-in generic annotations, and `|` unions consistently with the module. No formatter or import sorter is configured.
- Keep user-facing messages, comments, and docstrings consistent with the existing concise Chinese style and section banners.
- Use `page_progress()` for per-page OCR/rebuild `tqdm` bars and `log()` for diagnostics; both are progress-bar aware and keep output readable. Python warnings and MuPDF display errors are globally suppressed at CLI startup; do not rely on warnings for validation—inspect logs, fallback reports, and the actual PDF output.
- Preserve the single-pass, synchronous pipeline. State is carried by the `argparse` namespace, page-record dictionaries, small statistics dictionaries, font/glyph memoization, and work-directory artifacts.
- **Lazy imports are intentional:** keep `PaddleOCRVL` inside `run_ocr()` so layout-only iteration does not require initializing Paddle.
- **Coordinates are a compatibility boundary:** retain `use_layout_deform=False` and the cached `img_w`/`img_h` scaling. Do not mix OCR-image pixels, grayscale-analysis pixels, and PDF points without the existing scale factors.
- **Cache compatibility matters:** a cache hit requires a readable JSON record without `error` whose recorded page size (`page_w`/`page_h`) and source-page fingerprint (`src_fp`: SHA-256 of the page's content stream and referenced image/XObject streams) match the input—older caches lacking these fields are checked only on the fields present; records with `error` are retried automatically by the next OCR run. DPI and pipeline values are recorded but not validated, so use `--force`, a fresh work directory, or delete specific page JSON files after changing OCR-affecting options. Unreadable/incomplete records and size-mismatched records are treated as missing at build time (the original scan page is kept).
- **Preserve content on failure:** OCR runs per page and a failed page is recorded with `error` (retried on the next OCR run); missing/error/empty OCR records and page-layout failures retain the original scanned page, and if even copying the original page fails a blank page of the same size keeps later page numbers and bookmarks aligned. Font-subsetting failure is nonfatal. Keep these fallback boundaries rather than accidentally turning a bad page into a whole-document failure.
- Reuse cached OCR for layout changes. `--stage build` is the normal iteration path; changing OCR is unnecessary for font, spacing, table, or bookmark work.

## Important Files

| File | Relevance |
| --- | --- |
|`scanner2pdf.py`|Thin compatibility launcher for the CLI.|
|`scanner2pdf/`|Application package: CLI, OCR, cache schema, font/text/image/layout engines, PDF reconstruction, and output finalization.|
| `README.md` | User-facing setup, workflow, options, model-source guidance, GPU troubleshooting, and performance expectations. |
| `requirements.txt` | Runtime dependencies plus Paddle cu130 and Tsinghua extra indexes. Keep the GPU package configuration intact. |
| `.gitignore` | Excludes PDFs, `*_work/`, bytecode, and `.idea/`; local QA artifacts are not versioned. |
| `.idea/misc.xml` | Local Conda interpreter selection only; not portable runtime configuration. |

## Runtime/Tooling Preferences

- Python 3.12 on Windows with an NVIDIA GPU and CUDA 13.x driver is the documented, verified environment. Font discovery includes other operating systems, but those targets are not documented as verified.
- Use Conda for the environment and `pip install -r requirements.txt`; there is no `pyproject.toml`, lockfile, build backend, or alternative package-manager workflow.
- `paddlepaddle-gpu==3.4.0` uses the cu130 index configured in `requirements.txt`. Do not install `paddlepaddle` (CPU) alongside it: both write the same `paddle` package and can overwrite the GPU build.
- Keep `paddlex[ocr]==3.8.0`; its OCR extra is required by PaddleOCR-VL. `pymupdf` and `numpy` are needed even for build-only runs.
- Optional `--backend` and `--server-url` support remote VLM serving; local native inference is the default.
- No repository lint, type-check, formatting, build, or coverage commands are defined. Do not invent tool requirements without adding their configuration deliberately.

## Testing & QA

There are no automated tests, test-runner configuration, or coverage expectations. `test.pdf`, `test_hd.pdf`, and `test_hd_work/` are ignored local manual-QA assets, not a portable test suite.

For syntax and CLI smoke checks:

```powershell
python -m py_compile scanner2pdf.py
python scanner2pdf.py -h
```

For pure helpers, use focused assertions without running OCR, for example:

```powershell
python -c "from scanner2pdf import parse_pages; assert parse_pages('1-3,3,5', 6) == [0, 1, 2, 4]"
```

For OCR or end-to-end changes, limit the page range and write to ignored QA paths:

```powershell
python scanner2pdf.py test.pdf -o test_qa.pdf --pages 1-3 --device gpu:0 --debug-boxes
```

For layout-only changes, reuse the matching populated cache:

```powershell
python scanner2pdf.py test.pdf -o test_qa.pdf --pages 1-3 --stage build --debug-boxes
```

`--debug-boxes` draws block boxes and labels directly into the PDF; it is diagnostic output, not a clean deliverable. Repeat the relevant check without this flag before final delivery.

Inspect logs for page errors, original-page fallbacks, missing glyphs, and font-subsetting warnings. A zero exit status or created PDF alone does not prove OCR/layout success because failed pages can be retained as original scans. Check the resulting PDF for searchable/selectable text, alignment, tables, cropped graphics, and bookmarks as relevant to the change. First model loading and OCR can be slow; prefer cached builds and small page ranges, and reserve full-document runs for final validation when necessary.
