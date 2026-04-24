import argparse
import json
from pathlib import Path

from ocr_core import OCRPipeline, PipelineConfig


def list_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])


def main():
    parser = argparse.ArgumentParser(description="Batch OCR + table extraction for adib documents")
    parser.add_argument("--input", default="adib_documents", help="Input folder with document images")
    parser.add_argument("--out", default="batch_results.json", help="Combined output JSON")
    parser.add_argument("--lang", default="en", help="PaddleOCR language")
    args = parser.parse_args()

    input_dir = Path(args.input)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")

    images = list_images(input_dir)
    if not images:
        raise RuntimeError(f"No images found in folder: {input_dir}")

    config = PipelineConfig(ocr_lang=args.lang)
    pipeline = OCRPipeline(config)

    results = []
    success = 0
    failed = 0

    for idx, image_path in enumerate(images, start=1):
        print(f"[{idx}/{len(images)}] {image_path.name}...")
        try:
            output = pipeline.process_image(str(image_path))
            results.append(output)
            success += 1
            print(f"  ✓ tables={output['statistics']['tables_detected']} ocr_conf={output['statistics']['ocr_average_confidence']:.3f}")
        except Exception as exc:
            failed += 1
            results.append(
                {
                    "status": "error",
                    "document": {"path": str(image_path), "name": image_path.name},
                    "error": str(exc),
                }
            )
            print(f"  ✗ {exc}")

    payload = {
        "summary": {
            "total": len(images),
            "success": success,
            "failed": failed,
        },
        "results": results,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nDone")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
