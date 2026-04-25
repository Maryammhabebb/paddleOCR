from dataclasses import dataclass


@dataclass
class PipelineConfig:
    """Configuration for PaddleOCR + PPStructure pipeline."""

    ocr_lang: str = "ar"
    # Comma-separated languages, e.g. "ar,en". If empty, falls back to ocr_lang.
    ocr_langs: str = "ar,en"
    table_min_cells: int = 2
    text_confidence_threshold: float = 0.4
    use_doc_unwarping: bool = False
    use_doc_orientation_classify: bool = True
