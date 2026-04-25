from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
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

        # Initialize models with angle classifier enabled for scanned pages
        self.models: Dict[str, PaddleOCR] = {
            lang: PaddleOCR(
                lang=lang,
                use_angle_cls=self.config.use_angle_classifier,
                use_doc_orientation_classify=self.config.use_doc_orientation_classify,
            )
            for lang in self.langs
        }

    def _bbox_is_valid(self, bbox: List | Tuple | np.ndarray) -> bool:
        """
        Validate bbox: not too small, not extreme aspect ratio.
        Filters noise and artifacts.
        
        Args:
            bbox: [x1, y1, x2, y2] or similar coordinate list
        
        Returns:
            True if bbox passes validation
        """
        try:
            if isinstance(bbox, np.ndarray):
                bbox = bbox.tolist()
            
            if not bbox or len(bbox) < 4:
                return False
            
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            
            # Check minimum size
            if width < self.config.min_bbox_width or height < self.config.min_bbox_height:
                return False
            
            # Check aspect ratio (filter 1x100 or 100x1 noise)
            aspect_ratio = width / (height + 1e-5)
            if aspect_ratio > self.config.max_aspect_ratio or aspect_ratio < self.config.min_aspect_ratio:
                return False
            
            return True
        except (ValueError, TypeError, IndexError):
            return False
    
    def _extract_bbox_region(self, image: np.ndarray, bbox: List | Tuple) -> np.ndarray | None:
        """
        Extract image region corresponding to bbox.
        
        Args:
            image: Full image
            bbox: [x1, y1, x2, y2]
        
        Returns:
            Cropped region or None if invalid
        """
        try:
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            
            # Clip to image bounds
            h, w = image.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return None
            
            region = image[y1:y2, x1:x2]
            return region if region.size > 0 else None
        except (ValueError, IndexError):
            return None
    
    def _reocr_low_confidence_region(
        self,
        image: np.ndarray,
        bbox: List | Tuple,
        lang: str,
        current_conf: float,
    ) -> Dict[str, Any] | None:
        """
        Re-OCR a low-confidence region at higher scale for better accuracy.
        
        Args:
            image: Full image
            bbox: Original bbox
            lang: Language code
            current_conf: Current confidence (for comparison)
        
        Returns:
            New OCR result dict or None if re-OCR failed/no improvement
        """
        if current_conf > self.config.low_confidence_threshold:
            return None  # Good enough, no need to re-OCR
        
        # Extract region
        region = self._extract_bbox_region(image, bbox)
        if region is None or region.size == 0:
            return None
        
        # Upscale region
        scale = self.config.fallback_scale_factor
        h, w = region.shape[:2]
        upscaled = cv2.resize(region, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        
        # Re-recognize with appropriate model
        model = self.models.get(lang)
        if not model:
            return None
        
        try:
            pages = model.predict(upscaled)
            if not pages or not pages[0]:
                return None
            
            page = pages[0]
            texts = page.get("rec_texts", []) if hasattr(page, "get") else []
            scores = page.get("rec_scores", []) if hasattr(page, "get") else []
            
            if not texts:
                return None
            
            # Get best result
            best_idx = int(np.argmax(scores)) if scores else 0
            new_text = str(texts[best_idx])
            new_conf = float(scores[best_idx]) if best_idx < len(scores) else 0.0
            
            # Only use if improvement is significant (>0.1 absolute or >10% relative)
            conf_gain = new_conf - current_conf
            if conf_gain < 0.05:
                return None
            
            return {
                "text": new_text,
                "confidence": new_conf,
                "fallback": True,
                "original_confidence": current_conf,
            }
        except Exception:
            return None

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
                
                # Skip very low confidence hits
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
                
                # Filter invalid bboxes (tiny, extreme aspect ratio)
                if not self._bbox_is_valid(box):
                    continue
                
                # Try low-confidence fallback re-OCR
                fallback_result = None
                if self.config.enable_low_confidence_fallback:
                    fallback_result = self._reocr_low_confidence_region(image, box, lang, conf)
                
                # Use fallback result if found and better
                if fallback_result:
                    text_value = fallback_result["text"]
                    conf = fallback_result["confidence"]

                line = {
                    "index": global_index,
                    "lang": lang,
                    # Keep original OCR text as-is to preserve punctuation such as -, / and \
                    "text": text_value,
                    "confidence": conf,
                    "bbox": box,
                }
                if fallback_result:
                    line["fallback"] = True
                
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
