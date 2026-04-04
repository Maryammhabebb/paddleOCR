# Production OCR Pipeline - Setup & Deployment Guide

## Overview

This is a production-grade OCR pipeline designed for scanning hard documents with support for:

- **Multi-language**: Arabic + English with RTL support
- **Document types**: Including tables, watermarks, and signatures
- **Local processing**: No cloud dependencies
- **CPU & GPU**: CPU for Mac development, GPU deployment ready

## 📁 Project Structure

```
paddleOCR/
├── config.py              # Pipeline configuration
├── preprocessing.py       # Image preprocessing & enhancement
├── ocr_engine.py          # Core OCR engine (PaddleOCR wrapper)
├── postprocessing.py      # Result validation & text correction
├── ocr_pipeline.py        # Main pipeline orchestrator
├── paddle_test.py         # Test script
└── requirements.txt       # Python dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Activate your virtual environment
source ocr_env/bin/activate

# Install required packages
pip install opencv-python
pip install numpy
pip install pydantic
pip install pdf2image  # For PDF document handling
pip install pytesseract  # Optional: for table extraction
```

### 2. Test the Pipeline

```bash
# Ensure you have a test image
# Place it as 'test_mix.jpg' in the paddleOCR directory

python paddle_test.py
```

### 3. Expected Output

- Extracted text with confidence scores
- Processed image saved as `test_mix_processed.jpg`
- Detailed results saved as `test_mix_results.json`
- Statistics on OCR quality and language distribution

## 📋 Configuration Guide

### Basic CPU Configuration (Mac Development)

```python
from config import CPU_CONFIG
from ocr_pipeline import OCRPipeline

pipeline = OCRPipeline(config=CPU_CONFIG)
result = pipeline.process_image('document.jpg')
```

### GPU Configuration (For Deployment)

```python
from config import GPU_CONFIG
from ocr_pipeline import OCRPipeline

pipeline = OCRPipeline(config=GPU_CONFIG)
result = pipeline.process_image('document.jpg')
```

### Custom Configuration

```python
from config import OCRConfig
from ocr_pipeline import OCRPipeline

custom_config = OCRConfig(
    use_gpu=False,
    languages=['ar', 'en'],
    enable_denoising=True,
    enable_deskew=True,
    enable_contrast_enhancement=True,
    min_confidence_threshold=0.5,
    detect_tables=True
)

pipeline = OCRPipeline(config=custom_config)
```

## 🔧 Pipeline Components

### 1. Preprocessing (`preprocessing.py`)

Handles document image enhancement:

- **Denoising**: Bilateral filtering to remove noise while preserving edges
- **Skew Detection & Correction**: Detects and corrects document rotation
- **Contrast Enhancement**: CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **Binarization**: Convert to binary for better text detection
- **Watermark Detection**: Identifies potential watermark regions

Example usage:

```python
from preprocessing import DocumentPreprocessor

image = DocumentPreprocessor.load_image('document.jpg')
image = DocumentPreprocessor.denoise(image)
image = DocumentPreprocessor.deskew(image)
image = DocumentPreprocessor.enhance_contrast(image)
```

### 2. OCR Engine (`ocr_engine.py`)

Multi-language OCR with PaddleOCR:

- Supports Arabic ('ar') and English ('en')
- Parallel processing for both languages
- Returns structured results with confidence scores
- Coordinates for bounding boxes
- Language detection per block

Example usage:

```python
from ocr_engine import MultiLanguageOCREngine
from config import CPU_CONFIG

engine = MultiLanguageOCREngine(config=CPU_CONFIG)
results = engine.process_document(image)
stats = engine.get_document_statistics(results)
```

### 3. Post-Processing (`postprocessing.py`)

Validates and cleans OCR results:

- Text normalization and cleaning
- Language-specific error correction
- Confidence validation
- Quality scoring (good/medium/low)
- Arabic RTL text handling
- Suspicious pattern detection

Example usage:

```python
from postprocessing import OCRPostProcessor

processed = OCRPostProcessor.process_results(ocr_results)
print(processed['full_text'])
print(processed['quality_metrics'])
```

### 4. Main Pipeline (`ocr_pipeline.py`)

Orchestrates all components:

- Single image processing
- Batch processing
- Results export (JSON)
- Performance metrics
- Detailed logging

Example usage:

```python
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG

pipeline = OCRPipeline(config=CPU_CONFIG)

# Single image
result = pipeline.process_image('document.jpg')

# Batch processing
results = pipeline.batch_process(['doc1.jpg', 'doc2.jpg', 'doc3.jpg'])

# Get pipeline info
info = pipeline.get_pipeline_info()
```

## 📊 Output Format

### Single Document Processing

```json
{
  "status": "success",
  "document": {
    "path": "test_mix.jpg",
    "processed_time_seconds": 2.34
  },
  "raw_ocr": {
    "arabic_results": [...],
    "english_results": [...]
  },
  "processed": {
    "valid_results": [...],
    "invalid_results": [...],
    "full_text": "extracted text",
    "quality_metrics": {...}
  },
  "statistics": {
    "ocr": {...},
    "quality": {...}
  },
  "final_text": "extracted text"
}
```

## 🎯 Performance Metrics

The pipeline provides detailed metrics:

```python
result = pipeline.process_image('document.jpg')
stats = result['statistics']

# OCR Statistics
ocr_stats = stats['ocr']
print(f"Total blocks: {ocr_stats['total_blocks']}")
print(f"Arabic blocks: {ocr_stats['arabic_blocks']}")
print(f"English blocks: {ocr_stats['english_blocks']}")
print(f"Average confidence: {ocr_stats['average_confidence']}")

# Quality Metrics
quality = stats['quality']
print(f"Valid blocks: {quality['valid_blocks']}")
print(f"Quality distribution: {quality['text_quality_distribution']}")
```

## 🚀 GPU Deployment (Future)

When deploying to GPU-enabled devices:

### 1. Install GPU Support

```bash
# For NVIDIA GPU with CUDA
pip install paddlepaddle-gpu

# Or for CPU (always works)
pip install paddlepaddle
```

### 2. Update Configuration

```python
from config import GPU_CONFIG
from ocr_pipeline import OCRPipeline

# GPU is automatically detected and used
pipeline = OCRPipeline(config=GPU_CONFIG)
```

### 3. Optimize for GPU

- Set `use_gpu=True` in config
- Increase batch_size for better throughput
- Increase num_threads for preprocessing
- Monitor VRAM usage

## 🔍 Troubleshooting

### Model Download Issues

```bash
# Models auto-download on first use
# If it fails, manually download:
mkdir -p ~/.paddleocr/
# Models will be cached here
```

### Memory Issues (Mac/Limited RAM)

```python
from config import OCRConfig

# Use conservative config
config = OCRConfig(
    use_gpu=False,
    num_threads=2,  # Reduce threads
    batch_size=1,   # Process one at a time
)
```

### Arabic Text Issues

- Ensure diacritics are properly handled
- Text direction detection is automatic
- RTL text is properly normalized

### Low Confidence Results

```python
from config import CPU_CONFIG

config = CPU_CONFIG
config.enable_denoising = True
config.enable_contrast_enhancement = True
config.min_confidence_threshold = 0.3  # Lower threshold

pipeline = OCRPipeline(config=config)
```

## 📈 Next Steps

1. **Test with sample documents**: Place real documents and test
2. **Fine-tune preprocessing**: Adjust parameters based on document type
3. **Implement table extraction**: Use pytesseract for structured table data
4. **Add signature detection**: Implement region-based signature detection
5. **Deploy on GPU**: Set up CUDA and deploy to GPU device
6. **Production API**: Wrap pipeline in FastAPI for production service

## 🔗 Related Files

- `config.py`: All configuration settings
- `preprocessing.py`: Image enhancement techniques
- `ocr_engine.py`: Core OCR implementation
- `postprocessing.py`: Result validation
- `ocr_pipeline.py`: Pipeline orchestration
- `paddle_test.py`: Test/demo script

## 📝 Notes

- Models download on first run (can take time)
- All results include confidence scores for validation
- JSON output includes full coordinates for bounding boxes
- Post-processing automatically handles language-specific corrections
- Pipeline is designed to be modular for easy extension
