# PaddleOCR + PPStructure Pipeline

This project now uses a real multi-file pipeline (not a single script only).

## What It Does

1. Full document OCR using `PaddleOCR`
2. Table structure + cell extraction using `PPStructureV3`
3. Per-line and per-cell confidence extraction
4. Aggregated confidence metrics at OCR/table/overall levels
5. Single-image and batch-folder processing

## Project Layout

- `ocr_core/config.py`: pipeline configuration
- `ocr_core/helpers.py`: HTML parsing and utility helpers
- `ocr_core/ocr_engine.py`: PaddleOCR text extraction
- `ocr_core/table_extractor.py`: PPStructure table/cell extraction
- `ocr_core/pipeline.py`: orchestrates full flow
- `run_ppstructure.py`: single-image runner (uses pipeline)
- `batch_process_adib.py`: batch runner for folder processing

## Setup

```bash
cd /Users/maryamhabeb/Desktop/paddleOCR
source ocr_env/bin/activate
pip install -r requirements.txt
```

## Single Image

```bash
python run_ppstructure.py --image adib_documents/2471258_0.jpg --out outputs/single_result.json --lang en
```

## Batch Folder

```bash
python batch_process_adib.py --input adib_documents --out batch_results.json --lang en
```

## Output Highlights

- `ocr.lines`: full text lines with confidence and boxes
- `tables[].table_data`: headers, rows, shape
- `tables[].cells`: row/col cell text with confidence and box
- `statistics.ocr_average_confidence`
- `statistics.tables_average_confidence`
- `statistics.overall_average_confidence`

## Notes

- First run may download official Paddle models.
- Offline mode works if models are already cached.
- In this environment, both models use `.predict(...)` APIs.
