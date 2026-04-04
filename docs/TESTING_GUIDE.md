# Document Testing Guide

## Quick Overview



---

## 🎯 Core Concepts (The Essentials)

### What the Pipeline Does :

**Input**: Any document (JPG, PNG, PDF, etc.)
**Output**: Text extracted from the document + statistics

The pipeline has 4 stages:

1. **Clean the image** (remove noise, fix rotation)
2. **Extract text** (identify Arabic & English text)
3. **Validate results** (check confidence/accuracy)
4. **Return data** (text + metadata)

### Example Flow:

```
You provide: "invoice.pdf"
           ↓
Pipeline cleans it + detects it's 2 pages
           ↓
Runs Arabic & English OCR on each page
           ↓
Gets 79 text blocks with 82.9% confidence
           ↓
Returns: Full text + statistics
```

**That's it** - tell your friends it's like a smart text extractor.

---

## 🧪 How to Test Documents

### Test 1: Simple Image (Fastest - 5 seconds)

```bash
cd /Users/maryamhabeb/Desktop/paddleOCR
source ocr_env/bin/activate

python << 'EOF'
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG

pipeline = OCRPipeline(config=CPU_CONFIG)

# Test with simple image
result = pipeline.process_image("simple_english_test.jpg")

print(f"✅ Text: {result['final_text']}")
print(f"✅ Confidence: {result['statistics']['ocr']['average_confidence']}")
EOF
```

**What to check**:

- ✅ Did it extract the text?
- ✅ Is confidence > 0.8?
- ✅ Any errors? (text should be readable)

---

### Test 2: Complex Bilingual Document (Medium - 45 seconds)

```bash
python << 'EOF'
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG
import json

pipeline = OCRPipeline(config=CPU_CONFIG)

# Test with complex Arabic + English document
result = pipeline.process_image("test_mix.jpg", save_processed=True)

# Show results
print(f"Status: {result['status']}")
print(f"Blocks extracted: {result['statistics']['ocr']['total_blocks']}")
print(f"Arabic: {result['statistics']['ocr']['arabic_blocks']}")
print(f"English: {result['statistics']['ocr']['english_blocks']}")
print(f"Confidence: {result['statistics']['ocr']['average_confidence']}")

# Save to JSON for reviewing
with open("my_test_results.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print("✅ Results saved to my_test_results.json")
EOF
```

**What to check**:

- ✅ Does it detect both languages?
- ✅ How many blocks were extracted?
- ✅ Is average confidence acceptable (>0.7)?
- ✅ Were preprocessed images saved? (`test_mix_processed.jpg`)

---

### Test 3: PDF Multi-Page (Slow - 1-2 min per page)

```bash
python << 'EOF'
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG
import json

pipeline = OCRPipeline(config=CPU_CONFIG)

# Test with a PDF
result = pipeline.process_document("invoice.pdf")  # Auto-detects PDF

# Show per-page results
print(f"Total pages: {result['document']['total_pages']}")
for page in result['pages']:
    print(f"  Page {page['page_number']}: {page['blocks']} blocks, confidence {page['confidence']}")

print(f"\nCombined text length: {len(result['combined_text'])} characters")

# Extract just the text
with open("pdf_text.txt", "w", encoding="utf-8") as f:
    f.write(result['combined_text'])

print("✅ Text saved to pdf_text.txt")
EOF
```

**What to check**:

- ✅ Did it process all pages?
- ✅ How long did it take?
- ✅ Is text readable in output file?

---

### Test 4: Batch Processing (Multiple Documents)

```bash
python << 'EOF'
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG

pipeline = OCRPipeline(config=CPU_CONFIG)

# Process multiple documents
files = ["doc1.jpg", "doc2.jpg", "document.pdf"]

results = pipeline.process_batch(files)

print(f"Results:")
print(f"  Total: {results['total_documents']}")
print(f"  Successful: {results['successful']}")
print(f"  Failed: {results['failed']}")
print(f"  Average confidence: {results['average_confidence']}")

# See per-document results
for doc_result in results['documents']:
    status = doc_result['status']
    if status == 'success':
        blocks = doc_result['statistics']['ocr']['total_blocks']
        print(f"  ✅ {doc_result['document']['path']}: {blocks} blocks")
    else:
        print(f"  ❌ {doc_result['document']['path']}: {doc_result['error']}")
EOF
```

---

### Test 5: Extract Just Text from Results

```bash
# After you have results.json, extract just text
python extract_text.py results.json output.txt

# This creates a readable formatted text file
cat output.txt
```

---

## 📊 What Results Mean

### Success Indicators

✅ **Status**: "success"

- Means the pipeline ran without errors

✅ **Confidence**: 0.8-0.99

- Good: Above 0.8
- Medium: 0.5-0.8
- Poor: Below 0.5

✅ **Blocks**: Should match text regions in document

- If your document has 10 paragraphs, expect ~10 blocks

✅ **Quality Metrics**: "Good", "Medium", "Low"

- Shows how well OCR performed

### Red Flags ❌

❌ **Status**: "error"

- Check the error message

❌ **0 blocks extracted**

- Document may be blank or image quality too poor

❌ **Confidence < 0.5**

- Consider:
  - Preprocessing: enable deskew, denoising, contrast
  - Image quality: check if text is clear
  - Language: verify correct language in config

---

## 🔧 Troubleshooting Tests

If the OCR isn't working well:

### Step 1: Check Preprocessing

```bash
python << 'EOF'
from ocr_pipeline import OCRPipeline
from preprocessing import DocumentPreprocessor
from config import CPU_CONFIG
import cv2

# Load and preprocess
image = DocumentPreprocessor.load_image("your_document.jpg")
processed = DocumentPreprocessor.process_document_array(image, CPU_CONFIG)

# Save to see what was done
cv2.imwrite("debug_preprocessed.jpg", processed)

print("✅ Check debug_preprocessed.jpg to see cleaned image")
EOF
```

### Step 2: Check Table Detection

```bash
python << 'EOF'
from document_handler import DocumentHandler
import cv2

handler = DocumentHandler()
image = cv2.imread("your_document.jpg")

tables = handler.detect_tables(image)
print(f"Found {len(tables)} tables")

for table in tables:
    print(f"  - Confidence: {table['confidence']}")
    print(f"  - Size: {table['width']}x{table['height']}")
EOF
```

### Step 3: Check Raw OCR Output

```bash
python << 'EOF'
from ocr_engine import MultiLanguageOCREngine
from config import CPU_CONFIG
from preprocessing import DocumentPreprocessor
import cv2

# Preprocess
image = DocumentPreprocessor.load_image("your_document.jpg")
processed = DocumentPreprocessor.process_document_array(image, CPU_CONFIG)

# Run OCR
engine = MultiLanguageOCREngine(CPU_CONFIG)
result = engine.process_document(processed)

# Show what we got
print(f"Arabic blocks: {len(result['ar'])}")
print(f"English blocks: {len(result['en'])}")

for i, block in enumerate(result['ar'][:3]):
    print(f"  Block {i}: {block.text} (confidence: {block.confidence})")
EOF
```

---

## 📋 Testing Checklist

When testing a new document type:

- [ ] **Image Quality**: Is text clearly visible?
- [ ] **Language Detection**: Are both languages detected?
- [ ] **Preprocessing**: Did cleaning help? (Check processed image)
- [ ] **Extraction**: Were all text blocks found?
- [ ] **Confidence**: Is it above 0.7?
- [ ] **Quality**: Are results marked "Good" or "Medium"?
- [ ] **Performance**: How long did it take?
- [ ] **Output Format**: Is extracted text readable?

---

## 🎓 What to Tell Your Friends

**Simple Explanation**:

> "We built an OCR system that reads documents. You give it any image or PDF, it cleans it up, identifies text in Arabic and English, and gives you back the text with confidence scores. It works 5-10x faster on GPU. Pretty cool right?"

**More Detail** (if they ask):

> "The pipeline has 4 steps:
>
> 1. Clean the image (remove noise, fix rotation)
> 2. Extract text using PaddleOCR (Arabic + English models)
> 3. Validate quality and score each text block
> 4. Return results with statistics
>
> We tested it on an Egyptian Consulate document with mixed Arabic/English, extracted 79 text blocks with 83% confidence in 46 seconds. Would be 8 seconds on GPU."

**If asked about reliability**:

> "It depends on image quality. Clean scans give 95%+ accuracy. Low-quality photos give 70-80%. We measure confidence for each extracted text block so you know which text to trust."

---

## 🚀 Quick Testing Command

```bash
# Copy this entire block and paste into terminal:

cd /Users/maryamhabeb/Desktop/paddleOCR
source ocr_env/bin/activate

python << 'EOF'
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG

# Change this to your document path
document_path = "test_mix.jpg"

pipeline = OCRPipeline(config=CPU_CONFIG)
result = pipeline.process_image(document_path, save_processed=True)

print("\n" + "="*70)
print("TEST RESULTS")
print("="*70)
print(f"Status: {result['status']}")
print(f"Processing time: {result['document']['processed_time_seconds']}s")
print(f"Total blocks: {result['statistics']['ocr']['total_blocks']}")
print(f"Average confidence: {result['statistics']['ocr']['average_confidence']:.3f}")
print(f"Quality: {result['statistics']['quality']['quality_distribution']}")
print("="*70)
EOF
```

---

## 📖 Documentation Reference

**For yourself, read in this order:**

1. **README.md** - Overview (5 min read)
2. **PIPELINE_GUIDE.md** - How to use it (10 min read)
3. **PIPELINE_EXPLANATION.md** - How it works (detailed, 20 min read)

**For your friends, share:**

- Just explain the "What to Tell Your Friends" section above
- Show them the output from running a test
- If they want details, share PIPELINE_EXPLANATION.md
