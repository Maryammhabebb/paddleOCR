#!/usr/bin/env python
"""
Offline deployment configuration for PaddleOCR
Use this config on machines without internet access

Place the models directory in the same location as your project and import:
    from offline_config import OFFLINE_CONFIG
    pipeline = OCRPipeline(config=OFFLINE_CONFIG)
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from ocr_core.config import OCRConfig

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent

# Load .env from the current project directory or any parent directory.
load_dotenv()

MODELS_ENV_VAR = "PADDLE_OCR_MODELS_DIR"
DEVICE_ENV_VAR = "PADDLE_OCR_DEVICE"


def _resolve_paddle_home() -> Path:
    """Resolve the local Paddle home from .env or fall back to ./models."""
    configured_path = os.getenv(MODELS_ENV_VAR)
    if configured_path:
        models_path = Path(configured_path).expanduser().resolve()
        return models_path.parent if models_path.name == "official_models" else models_path

    return PROJECT_ROOT / "models"

# Paddle home for bundled models.
# Expected structure: models/official_models/
PADDLE_HOME = _resolve_paddle_home()
MODELS_PATH = PADDLE_HOME / "official_models"

# Create offline configuration
OFFLINE_CONFIG = OCRConfig(
    languages=['ar', 'en'],
    model_dir=str(PADDLE_HOME),  # Use local Paddle home containing official_models/
    device=os.getenv(DEVICE_ENV_VAR, 'cpu'),  # Set to gpu:0 in .env to use GPU
    
    # Preprocessing settings for scanned documents
    enable_denoising=True,
    enable_deskew=True,
    enable_contrast_enhancement=True,
    watermark_removal=False,
    
    # OCR settings
    min_confidence_threshold=0.3,
    detect_tables=True,
    detect_signatures=True,
    
    # Performance
    batch_processing=True,
    batch_size=8
)


# Verify models exist before using this config
def verify_offline_models():
    """Check if all required models are present"""
    if not MODELS_PATH.exists():
        raise FileNotFoundError(
            f"❌ Models directory not found at: {MODELS_PATH}\n"
            f"   Expected structure: models/official_models/\n"
            f"   Please copy the .paddlex models directory to: {MODELS_PATH.parent}"
        )
    
    required_models = [
        'PP-LCNet_x1_0_doc_ori',
        'UVDoc',
        'PP-LCNet_x1_0_textline_ori',
        'PP-OCRv5_server_det',
        'arabic_PP-OCRv5_mobile_rec',
        'en_PP-OCRv5_mobile_rec'
    ]
    
    missing = []
    for model in required_models:
        model_path = MODELS_PATH / model
        if not model_path.exists():
            missing.append(model)
    
    if missing:
        raise FileNotFoundError(
            f"❌ Missing required models:\n" +
            '\n'.join(f"   • {m}" for m in missing) +
            f"\n   Check {MODELS_PATH}"
        )
    
    print(f"✓ All models verified at: {MODELS_PATH}")
    return True


if __name__ == "__main__":
    # Test verification
    try:
        verify_offline_models()
        print(f"✓ Offline configuration is ready!")
        print(f"  Models path: {MODELS_PATH}")
        print(f"  Env var: {MODELS_ENV_VAR}={os.getenv(MODELS_ENV_VAR, '(not set)')}")
        print(f"  Env var: {DEVICE_ENV_VAR}={os.getenv(DEVICE_ENV_VAR, 'cpu')}")
        print(f"  Use: from offline_config import OFFLINE_CONFIG")
    except FileNotFoundError as e:
        print(e)
