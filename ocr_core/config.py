from dataclasses import dataclass


@dataclass
class PipelineConfig:
    """Configuration for PaddleOCR + PPStructure pipeline."""

    ocr_lang: str = "en"
    table_min_cells: int = 2
    text_confidence_threshold: float = 0.0
    use_doc_unwarping: bool = False
    use_doc_orientation_classify: bool = True
