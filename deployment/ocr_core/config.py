"""Configuration settings for OCR Pipeline"""
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class OCRConfig:
    """OCR Pipeline Configuration"""
    
    # Language settings
    languages: List[str] = None  # Will be set in __post_init__
    
    # PaddleOCR settings
    # For offline deployment, set this to local model path (e.g., "./models/official_models")
    # For online mode (default), leave as None to auto-download from internet
    model_dir: str = None  # Auto-download if None. Set to local path for offline mode.
    device: str = 'cpu'  # Use 'cpu' by default for broader compatibility
    
    # Preprocessing settings
    target_dpi: int = 300  # DPI for scanned documents
    enable_denoising: bool = True
    enable_deskew: bool = True
    enable_contrast_enhancement: bool = True
    watermark_removal: bool = False  # Disable to preserve original quality
    
    # OCR processing settings
    min_confidence_threshold: float = 0.3  # Include results > 30%
    detect_tables: bool = True
    detect_signatures: bool = True
    
    # Table extraction settings
    table_min_confidence: float = 0.5
    
    
    # Performance settings
    batch_processing: bool = True
    batch_size: int = 8
    
    def __post_init__(self):
        if self.languages is None:
            self.languages = ['ar', 'en']  # Default: Arabic and English

# Default configuration instances
CPU_CONFIG = OCRConfig()

# Lightweight config for faster processing (PDF, digital documents)
FAST_CONFIG = OCRConfig(
    enable_denoising=False,  # Skip for clean PDFs
    enable_deskew=False,     # Skip for clean PDFs
    enable_contrast_enhancement=False,  # Skip for speed
    watermark_removal=False,  # Skip unless needed
    min_confidence_threshold=0.3
)

GPU_CONFIG = OCRConfig()
GPU_CONFIG.device = 'gpu:0'
DEV_CONFIG = OCRConfig(
    enable_denoising=True,
    enable_deskew=True,
    min_confidence_threshold=0.5
)
