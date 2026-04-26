"""
OCR Core Module - Multi-language OCR Pipeline
"""
from .config import OCRConfig, CPU_CONFIG, GPU_CONFIG
from .ocr_pipeline import OCRPipeline
from .ocr_engine import MultiLanguageOCREngine
from .preprocessing import DocumentPreprocessor
from .postprocessing import OCRPostProcessor
from .document_handler import DocumentHandler
from .extract_text import extract_text_from_json, format_text_for_readability

__version__ = "1.0.0"
__all__ = [
    "OCRPipeline",
    "OCRConfig",
    "CPU_CONFIG",
    "GPU_CONFIG",
    "MultiLanguageOCREngine",
    "DocumentPreprocessor",
    "OCRPostProcessor",
    "DocumentHandler",
    "extract_text_from_json",
    "format_text_for_readability",
]
