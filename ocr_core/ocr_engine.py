from typing import Any, Dict, List

import cv2
from paddleocr import PaddleOCR

from .config import PipelineConfig
from .helpers import safe_mean


class PaddleTextEngine:
    """Wrapper around PaddleOCR text detection/recognition."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = PaddleOCR(lang=config.ocr_lang)

    def extract(self, image) -> Dict[str, Any]:
        pages = self.model.predict(image)

        if not pages:
            return {
                "lines": [],
                "statistics": {
                    "line_count": 0,
                    "average_confidence": 0.0,
                    "min_confidence": 0.0,
                    "max_confidence": 0.0,
                },
            }

        page = pages[0]
        texts = page.get("rec_texts", []) if hasattr(page, "get") else []
        scores = page.get("rec_scores", []) if hasattr(page, "get") else []
        boxes = page.get("rec_boxes", []) if hasattr(page, "get") else []

        lines: List[Dict[str, Any]] = []
        for i, text in enumerate(texts):
            conf = float(scores[i]) if i < len(scores) else 0.0
            if conf < self.config.text_confidence_threshold:
                continue
            box = boxes[i].tolist() if i < len(boxes) and hasattr(boxes[i], "tolist") else (boxes[i] if i < len(boxes) else None)
            lines.append(
                {
                    "index": i,
                    "text": str(text),
                    "confidence": conf,
                    "bbox": box,
                }
            )

        line_conf = [l["confidence"] for l in lines]
        stats = {
            "line_count": len(lines),
            "average_confidence": safe_mean(line_conf),
            "min_confidence": min(line_conf) if line_conf else 0.0,
            "max_confidence": max(line_conf) if line_conf else 0.0,
        }

        return {"lines": lines, "statistics": stats}

    @staticmethod
    def read_image(image_path: str):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        return image
