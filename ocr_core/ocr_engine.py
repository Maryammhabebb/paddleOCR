from typing import Any, Dict, List

import cv2
from paddleocr import PaddleOCR

from .config import PipelineConfig
from .helpers import safe_mean


class PaddleTextEngine:
    """Wrapper around PaddleOCR text detection/recognition."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        raw_langs = config.ocr_langs if config.ocr_langs else config.ocr_lang
        self.langs = [lang.strip() for lang in raw_langs.split(",") if lang.strip()]
        if not self.langs:
            self.langs = ["en"]

        self.models: Dict[str, PaddleOCR] = {lang: PaddleOCR(lang=lang) for lang in self.langs}

    def extract(self, image) -> Dict[str, Any]:
        all_lines: List[Dict[str, Any]] = []
        per_language: Dict[str, Dict[str, Any]] = {}

        global_index = 0
        for lang, model in self.models.items():
            pages = model.predict(image)

            if not pages:
                per_language[lang] = {
                    "line_count": 0,
                    "average_confidence": 0.0,
                    "min_confidence": 0.0,
                    "max_confidence": 0.0,
                }
                continue

            page = pages[0]
            texts = page.get("rec_texts", []) if hasattr(page, "get") else []
            scores = page.get("rec_scores", []) if hasattr(page, "get") else []
            boxes = page.get("rec_boxes", []) if hasattr(page, "get") else []

            lang_lines: List[Dict[str, Any]] = []
            for i, text in enumerate(texts):
                conf = float(scores[i]) if i < len(scores) else 0.0
                if conf < self.config.text_confidence_threshold:
                    continue

                text_value = str(text)
                if not text_value.strip():
                    continue

                box = (
                    boxes[i].tolist()
                    if i < len(boxes) and hasattr(boxes[i], "tolist")
                    else (boxes[i] if i < len(boxes) else None)
                )

                line = {
                    "index": global_index,
                    "lang": lang,
                    # Keep original OCR text as-is to preserve punctuation such as -, / and \
                    "text": text_value,
                    "confidence": conf,
                    "bbox": box,
                }
                lang_lines.append(line)
                all_lines.append(line)
                global_index += 1

            lang_conf = [l["confidence"] for l in lang_lines]
            per_language[lang] = {
                "line_count": len(lang_lines),
                "average_confidence": safe_mean(lang_conf),
                "min_confidence": min(lang_conf) if lang_conf else 0.0,
                "max_confidence": max(lang_conf) if lang_conf else 0.0,
            }

        if not all_lines:
            return {
                "lines": [],
                "statistics": {
                    "languages": self.langs,
                    "line_count": 0,
                    "average_confidence": 0.0,
                    "min_confidence": 0.0,
                    "max_confidence": 0.0,
                    "per_language": per_language,
                },
            }

        line_conf = [l["confidence"] for l in all_lines]
        stats = {
            "languages": self.langs,
            "line_count": len(all_lines),
            "average_confidence": safe_mean(line_conf),
            "min_confidence": min(line_conf) if line_conf else 0.0,
            "max_confidence": max(line_conf) if line_conf else 0.0,
            "per_language": per_language,
        }

        return {"lines": all_lines, "statistics": stats}

    @staticmethod
    def read_image(image_path: str):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        return image
