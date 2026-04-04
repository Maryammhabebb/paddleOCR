# OCR Pipeline Architecture & Code Explanation

## Overview

This is a **production-grade OCR (Optical Character Recognition) pipeline** designed to extract text from documents in multiple languages (Arabic, English, and more). It's modular, efficient, and handles both image files and PDFs with table detection.

---

## Pipeline Architecture

```
INPUT DOCUMENT (Image/PDF)
        ↓
    [Document Handler]  ← Converts PDFs to images, detects tables
        ↓
    [Preprocessor]      ← Denoise, deskew, enhance contrast
        ↓
    [OCR Engine]        ← Extract text using PaddleOCR
        ↓
    [Postprocessor]     ← Validate, clean, correct text
        ↓
OUTPUT (Extracted Text + Metadata)
```

---

## Component Breakdown

### 1. **Document Handler** (`document_handler.py`)

**Purpose**: Handle multiple document formats

**Key Functions**:

- `load_document()` - Load JPG, PNG, PDF, TIFF, etc.
- `pdf_to_images()` - Convert PDF pages to image arrays
- `detect_tables()` - Find table regions using contour detection
- `extract_table_regions()` - Extract image crops of detected tables

**How It Works**:

```python
# Accepts any file format
doc_handler = DocumentHandler()
images = doc_handler.load_document("invoice.pdf")
# Returns list of images (one per PDF page)

tables = doc_handler.detect_tables(image)
# Finds grid-like structures (tables) using edge detection
```

**Technical Details**:

- Uses `pdf2image` library to convert PDFs to high-resolution images (300 DPI default)
- Table detection uses OpenCV Canny edge detection + morphological operations
- Calculates "table confidence" based on density of grid lines

---

### 2. **Preprocessor** (`preprocessing.py`)

**Purpose**: Prepare images for OCR to improve accuracy

**Key Functions**:

- `denoise()` - Remove noise while preserving text edges
- `deskew()` - Detect and correct page rotation
- `enhance_contrast()` - Improve text visibility
- `binarize()` - Convert to black & white
- `detect_watermarks()` - Find watermark regions

**How It Works**:

```python
processor = DocumentPreprocessor()
clean_image = processor.process_document_array(image, config)
# Pipeline runs in sequence:
# 1. Bilateral filter removes noise
# 2. Hough line detection finds and corrects skew angle
# 3. CLAHE adaptive histogram equalization boosts contrast
```

**Technical Details**:

- **Denoising**: Bilateral filter (preserves edges better than simple blur)
- **Deskew**: HoughLines detects dominant line angles, rotates image
- **Contrast**: CLAHE (Contrast Limited Adaptive Histogram Equalization) handles varying lighting
- **Watermark**: Template matching finds logo regions

---

### 3. **OCR Engine** (`ocr_engine.py`)

**Purpose**: Extract text using PaddleOCR models

**Key Functions**:

- `_init_models()` - Load language-specific models
- `extract_text()` - Run OCR on image
- `process_document()` - Extract text in all configured languages
- `get_document_statistics()` - Calculate confidence metrics

**How It Works**:

```python
engine = MultiLanguageOCREngine(config)
results = engine.process_document(image)

# Returns:
# results['ar'] = [OCRResult, OCRResult, ...]  for Arabic
# results['en'] = [OCRResult, OCRResult, ...]  for English
```

**Important: New API Format (Version 5+)**

The current PaddleOCR version returns results as:

```python
result = [
    {
        'rec_texts': ['text1', 'text2', ...],     # List of extracted texts
        'rec_scores': [0.95, 0.87, ...],          # Confidence scores
        'dt_polys': [bbox1, bbox2, ...]           # Bounding box polygons
    }
]
```

**Old format (don't use)**:

```python
# OLD - WRONG for current version
result[line_idx][detection_idx] = [bbox, [text, confidence]]
```

---

### 4. **Postprocessor** (`postprocessing.py`)

**Purpose**: Clean and validate OCR output

**Key Functions**:

- `clean_text()` - Remove artifacts, extra whitespace
- `fix_common_ocr_errors()` - Language-specific corrections
- `validate_result()` - Quality scoring (Good/Medium/Low)
- `process_results()` - Batch validation

**How It Works**:

```python
processor = OCRPostProcessor()
cleaned = processor.process_results(ocr_results)

# Returns:
{
    'full_text': 'cleaned combined text',
    'quality_metrics': {
        'total_blocks': 79,
        'valid_blocks': 60,
        'average_confidence': 0.829
    }
}
```

**Validation Rules**:

- ✅ **Good**: Confidence > 0.8 + valid character patterns
- ⚠️ **Medium**: Confidence 0.5-0.8 or some pattern issues
- ❌ **Low**: Confidence < 0.5 or many invalid characters

---

### 5. **Main Pipeline** (`ocr_pipeline.py`)

**Purpose**: Orchestrate all components

**Key Functions**:

- `process_document()` - Auto-detect file type and process
- `process_image()` - Handle image files
- `_process_pdf()` - Multi-page PDF handling
- `process_batch()` - Multiple documents at once

**How It Works**:

```python
pipeline = OCRPipeline(config=CPU_CONFIG)
result = pipeline.process_document("invoice.pdf")

# Returns complete result:
{
    'status': 'success',
    'document': {
        'path': 'invoice.pdf',
        'type': 'pdf',
        'total_pages': 3,
        'processed_time_seconds': 45.2
    },
    'pages': [
        {
            'page_number': 1,
            'text': 'extracted text...',
            'blocks': 15,
            'confidence': 0.89
        },
        ...
    ],
    'combined_text': 'all text from all pages...',
    'statistics': {
        'total_blocks': 45,
        'total_tables_detected': 2,
        'average_confidence': 0.87
    }
}
```

---

## Data Flow Example

Let's trace a real example:

```
1. INPUT: "invoice.pdf"
   ↓
2. DocumentHandler.load_document()
   → Converts PDF pages to images (300 DPI)
   → Detects 2 tables using edge detection
   ↓
3. Preprocessor.process_document_array()
   → Removes scan noise (bilateral filter)
   → Detects page is rotated 2°, corrects it
   → Enhances dark text in shadowed areas
   ↓
4. OCREngine.process_document()
   → Loads Arabic model + English model
   → Runs PaddleOCR on preprocessed image
   → Gets result: {rec_texts: [...], rec_scores: [...], dt_polys: [...]}
   → Parses format and creates OCRResult objects
   ↓
5. PostProcessor.process_results()
   → Combines Arabic + English results
   → Cleans OCR errors (ل vs I, 0 vs O)
   → Validates against patterns (Arabic vs English text)
   → Scores quality (Good/Medium/Low)
   ↓
6. OUTPUT: Complete results with:
   - Extracted text
   - Per-block confidence scores
   - Table regions identified
   - Quality metrics
   - Processing time
```

---

## Configuration System (`config.py`)

**OCRConfig** controls pipeline behavior:

```python
config = OCRConfig(
    languages=['ar', 'en'],           # Languages to detect
    enable_denoising=True,            # Remove noise
    enable_deskew=True,               # Correct rotation
    enable_contrast_enhancement=True,  # Improve visibility
    min_confidence_threshold=0.3,     # Include results > 30%
    detect_tables=True,               # Find table regions
    watermark_removal=True            # Remove logos/watermarks
)

# Predefined configs:
CPU_CONFIG  # For CPU-only (Mac, Linux, Windows)
GPU_CONFIG  # For GPU acceleration (RTX, CUDA)
```

---

## Usage Examples

### Example 1: Single Image

```python
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG

pipeline = OCRPipeline(config=CPU_CONFIG)
result = pipeline.process_image("document.jpg")

print(f"Extracted text: {result['final_text']}")
print(f"Confidence: {result['statistics']['ocr']['average_confidence']}")
```

### Example 2: PDF with Multiple Pages

```python
result = pipeline.process_document("invoice.pdf")

print(f"Pages processed: {result['document']['total_pages']}")
for page in result['pages']:
    print(f"Page {page['page_number']}: {page['text'][:100]}...")

print(f"All text combined:\n{result['combined_text']}")
```

### Example 3: Batch Processing

```python
files = ["doc1.jpg", "doc2.pdf", "doc3.png"]
batch_result = pipeline.process_batch(files)

print(f"Processed: {batch_result['successful']}/{batch_result['total_documents']}")
print(f"Average confidence: {batch_result['average_confidence']}")
```

### Example 4: Text Extraction & Comparison

```python
from extract_text import extract_text_from_json

# Get just the text from results JSON
text = extract_text_from_json("test_mix_results.json", "extracted.txt")
# Compare with original if available
```

---

## Performance Metrics

**test_mix.jpg example**:

- Input: 1024×725 image (Egyptian Consulate document)
- Processing time: ~46 seconds
- Extracted blocks: 79
- Arabic blocks: 41
- English blocks: 38
- Average confidence: 0.829 (Good)
- Valid blocks: 60

---

## Troubleshooting

### Issue: Low confidence scores

**Cause**: Poor image quality or extreme skew

**Solution**:

- Enable denoising and deskewing in config
- Ensure input image has good contrast
- Check if lighting is uneven (try contrast enhancement)

### Issue: Mixed up Arabic/English text

**Cause**: Both languages being detected on same text

**Solution**:

- Post-processor validates language patterns automatically
- Can adjust `min_confidence_threshold` to be more selective
- Check if document genuinely has mixed text

### Issue: Slow processing

**Cause**: OCR is computationally expensive

**Solution**:

- Use GPU config if you have NVIDIA GPU
- PDFs process slower due to page conversion
- Can optimize preprocessing (reduce DPI)

---

## Algorithm Details

### Skew Detection (Deskewing)

```
1. Convert image to grayscale
2. Apply Canny edge detection
3. Use HoughLines to find line angles
4. Calculate rotation angle from detected lines
5. Rotate image to align text horizontally
```

### Table Detection

```
1. Bilateral filter to preserve edges
2. Canny edge detection
3. Morphological operations (dilate, erode)
4. Find contours
5. Filter by size and aspect ratio
6. Calculate "grid density" for confidence score
```

### Confidence Validation

```
Raw OCR confidence × Language validation × Pattern match = Final confidence
```

---

## Integration with Teammates

When explaining to your team:

**Architects**: "It's a modular pipeline - each component is independent"
**Backend devs**: "Returns JSON with structured results"
**ML engineers**: "Uses PaddleOCR v5+ with format parsing"
**QA/Testing**: "Includes confidence metrics and quality tiers"
**DevOps**: "CPU-only by default, GPU ready with config change"
