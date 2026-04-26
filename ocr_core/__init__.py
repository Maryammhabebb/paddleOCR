"""
OCR Core Module - Multi-language OCR Pipeline with Table Extraction
"""
from .config import OCRConfig, CPU_CONFIG, GPU_CONFIG
from .ocr_pipeline import OCRPipeline
from .ocr_engine import MultiLanguageOCREngine
from .preprocessing import DocumentPreprocessor
from .postprocessing import (
    OCRPostProcessor,
    ResultsFormatter,
    extract_text_from_json,
    format_text_for_readability,
    compare_texts
)
from .document_handler import DocumentHandler
from .pp_structure_extractor import PPStructureExtractor
from .table_merger import TableMerger, TableNormalizer

__version__ = "2.0.0"
__all__ = [
    "OCRPipeline",
    "OCRConfig",
    "CPU_CONFIG",
    "GPU_CONFIG",
    "MultiLanguageOCREngine",
    "DocumentPreprocessor",
    "OCRPostProcessor",
    "ResultsFormatter",
    "DocumentHandler",
    "extract_text_from_json",
    "format_text_for_readability",
    "compare_texts",
    "PPStructureExtractor",
    "TableMerger",
    "TableNormalizer",
]
