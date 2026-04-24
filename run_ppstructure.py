import argparse
import json
from pathlib import Path

from ocr_core import OCRPipeline, PipelineConfig


def main():
    parser = argparse.ArgumentParser(description="Run full PaddleOCR + PPStructure pipeline")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--out", default="ppstructure_output.json", help="Path to output JSON file")
    parser.add_argument("--lang", default="en", help="PaddleOCR language")
    args = parser.parse_args()

    pipeline = OCRPipeline(PipelineConfig(ocr_lang=args.lang))
    output = pipeline.process_image(args.image)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Tables detected: {output['statistics']['tables_detected']}")
    print(f"OCR average confidence: {output['statistics']['ocr_average_confidence']:.3f}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
