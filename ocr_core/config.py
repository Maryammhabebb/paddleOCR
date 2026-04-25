from dataclasses import dataclass


@dataclass
class PipelineConfig:
    """Configuration for PaddleOCR + PPStructure pipeline."""

    ocr_lang: str = "ar"
    # Comma-separated languages, e.g. "ar,en". If empty, falls back to ocr_lang.
    ocr_langs: str = "ar,en"
    table_min_cells: int = 2
    
    # Text confidence thresholds
    text_confidence_threshold: float = 0.45  # Conservative: keep more detections
    low_confidence_threshold: float = 0.65  # For fallback re-OCR
    
    # Bbox filtering: reject tiny/extreme boxes
    min_bbox_width: int = 3  # Minimum box width in pixels (lowered from 5)
    min_bbox_height: int = 3  # Minimum box height in pixels (lowered from 5)
    max_aspect_ratio: float = 15.0  # Max width/height ratio (less restrictive)
    min_aspect_ratio: float = 0.08  # Min width/height ratio (less restrictive)
    
    # Paddle model settings
    use_doc_unwarping: bool = False
    use_doc_orientation_classify: bool = True  # Angle classifier for scanned pages
    use_angle_classifier: bool = True  # Important for rotated text
    
    # Fallback re-OCR for low confidence regions
    enable_low_confidence_fallback: bool = True
    fallback_scale_factor: float = 2.0  # Upscale region 2x for re-OCR
