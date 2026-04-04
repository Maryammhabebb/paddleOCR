# Advanced Usage Guide - Production OCR Pipeline

## 🎯 Use Cases & Implementations

### 1. Banking & Financial Documents

```python
from ocr_pipeline import OCRPipeline
from config import OCRConfig

# Config for financial documents (high accuracy)
financial_config = OCRConfig(
    use_gpu=False,  # Set to True for production
    languages=['ar', 'en'],
    min_confidence_threshold=0.7,  # Higher threshold for financial
    enable_denoising=True,
    enable_contrast_enhancement=True,
    detect_tables=True,  # Important for financial tables
)

class FinancialDocumentProcessor:
    def __init__(self):
        self.pipeline = OCRPipeline(config=financial_config)

    def extract_numbers(self, text: str):
        """Extract amounts and financial figures"""
        import re
        # Patterns for currency amounts
        patterns = [
            r'[\$€£] ?[\d,]+\.?\d{0,2}',  # Currency amounts
            r'[\d,]+(?:\.\d{2})?(?:\s*(?:USD|AED|SAR|EGP))?',  # Numbers with currency
        ]
        matches = []
        for pattern in patterns:
            matches.extend(re.findall(pattern, text))
        return matches

    def process_invoice(self, image_path: str):
        """Process invoice document"""
        result = self.pipeline.process_image(image_path)

        if result['status'] != 'success':
            return {'error': result.get('error')}

        extracted_text = result['final_text']
        amounts = self.extract_numbers(extracted_text)

        return {
            'full_text': extracted_text,
            'financial_figures': amounts,
            'confidence': result['statistics']['ocr']['average_confidence'],
            'processing_time': result['document']['processed_time_seconds']
        }

# Usage
processor = FinancialDocumentProcessor()
invoice_result = processor.process_invoice('invoice.jpg')
print(f"Extracted amounts: {invoice_result['financial_figures']}")
```

### 2. Legal & Government Documents

```python
from ocr_pipeline import OCRPipeline
from config import OCRConfig
import json
from datetime import datetime

# Config for legal documents
legal_config = OCRConfig(
    use_gpu=False,
    languages=['ar', 'en'],
    min_confidence_threshold=0.6,
    enable_deskew=True,
    watermark_removal=True,  # Remove watermarks from scans
    detect_signatures=True,  # Detect signature blocks
)

class LegalDocumentProcessor:
    def __init__(self):
        self.pipeline = OCRPipeline(config=legal_config)

    def extract_metadata(self, text: str):
        """Extract document metadata: dates, names, reference numbers"""
        import re

        metadata = {
            'dates': re.findall(r'\d{1,2}/\d{1,2}/\d{4}', text),
            'reference_numbers': re.findall(r'[A-Z]{2,}/\d{4}/\d{4,6}', text),
            'names': re.findall(r'(?:Mr\.|Ms\.|Mrs\.) \w+ \w+', text),
        }
        return metadata

    def process_legal_document(self, image_path: str):
        """Process legal document with metadata extraction"""
        result = self.pipeline.process_image(image_path)

        if result['status'] != 'success':
            return {'error': result.get('error')}

        text = result['final_text']
        metadata = self.extract_metadata(text)

        return {
            'document': image_path,
            'extracted_text': text,
            'metadata': metadata,
            'statistics': result['statistics'],
            'processing_timestamp': datetime.now().isoformat(),
            'confidence_score': result['statistics']['ocr']['average_confidence']
        }

# Usage
processor = LegalDocumentProcessor()
doc_result = processor.process_legal_document('contract.jpg')
print(json.dumps(doc_result['metadata'], indent=2))
```

### 3. Medical & Healthcare Records

```python
from ocr_pipeline import OCRPipeline
from config import OCRConfig

# Config for medical documents (highest accuracy)
medical_config = OCRConfig(
    use_gpu=True,  # Recommended for medical accuracy
    languages=['ar', 'en'],
    min_confidence_threshold=0.75,  # Very high threshold
    enable_denoising=True,
    enable_contrast_enhancement=True,
    detect_tables=True,  # For lab results
)

class MedicalRecordProcessor:
    def __init__(self):
        self.pipeline = OCRPipeline(config=medical_config)

    def validate_medical_text(self, text: str):
        """Validate extracted medical text"""
        import re

        validations = {
            'has_patient_id': bool(re.search(r'[A-Z]{2}\d{6,8}', text)),
            'has_dates': bool(re.search(r'\d{1,2}/\d{1,2}/\d{4}', text)),
            'has_measurements': bool(re.search(r'\d+\s*(?:mg|kg|ml|mmol)', text)),
        }
        return validations

    def process_medical_record(self, image_path: str):
        """Process medical record with validation"""
        result = self.pipeline.process_image(image_path)

        if result['status'] != 'success':
            return {'status': 'error', 'message': result.get('error')}

        text = result['final_text']

        # Check if confidence is high enough
        confidence = result['statistics']['ocr']['average_confidence']
        if confidence < 0.75:
            return {
                'status': 'low_confidence',
                'confidence': confidence,
                'message': 'Medical record requires high confidence for processing'
            }

        validations = self.validate_medical_text(text)

        return {
            'status': 'success',
            'text': text,
            'confidence': confidence,
            'validations': validations,
            'processing_time': result['document']['processed_time_seconds']
        }

# Usage
processor = MedicalRecordProcessor()
medical_result = processor.process_medical_record('prescription.jpg')
if medical_result['status'] == 'success':
    print(f"Confidence: {medical_result['confidence']:.2%}")
```

### 4. Batch Processing with Progress Tracking

```python
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG
from pathlib import Path
from tqdm import tqdm
import json

class BatchDocumentProcessor:
    def __init__(self, pipeline_config=None):
        self.pipeline = OCRPipeline(config=pipeline_config or CPU_CONFIG)
        self.results = []

    def process_folder(self, folder_path: str, file_pattern: str = '*.jpg'):
        """Process all documents in a folder"""
        folder = Path(folder_path)
        image_files = list(folder.glob(file_pattern))

        print(f"Found {len(image_files)} documents to process")

        for image_path in tqdm(image_files, desc="Processing documents"):
            result = self.pipeline.process_image(str(image_path))
            result['source_file'] = str(image_path)
            self.results.append(result)

        return self.generate_report()

    def generate_report(self):
        """Generate processing report"""
        successful = sum(1 for r in self.results if r.get('status') == 'success')
        failed = len(self.results) - successful

        confidences = []
        for result in self.results:
            if result.get('status') == 'success':
                conf = result['statistics']['ocr']['average_confidence']
                confidences.append(conf)

        report = {
            'total_documents': len(self.results),
            'successful': successful,
            'failed': failed,
            'success_rate': f"{(successful/len(self.results)*100):.1f}%",
            'average_confidence': sum(confidences)/len(confidences) if confidences else 0,
            'processing_summary': self.results
        }

        return report

    def save_report(self, output_file: str = 'batch_report.json'):
        """Save report to file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.generate_report(), f, ensure_ascii=False, indent=2)
        print(f"Report saved to {output_file}")

# Usage
processor = BatchDocumentProcessor()
report = processor.process_folder('./documents/scans')
print(f"Success rate: {report['success_rate']}")
processor.save_report()
```

### 5. Real-time Document Scanning (with Camera)

```python
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG, GPU_CONFIG
import cv2
import numpy as np

class RealtimeDocumentScanner:
    def __init__(self, use_gpu: bool = False):
        config = GPU_CONFIG if use_gpu else CPU_CONFIG
        self.pipeline = OCRPipeline(config=config)
        self.cap = cv2.VideoCapture(0)  # 0 for default camera

    def detect_document(self, frame):
        """Detect document edges in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply edge detection
        edges = cv2.Canny(gray, 100, 200)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # Find largest contour (likely the document)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)

            # Check if document is large enough
            if area > 10000:  # Minimum document size
                return largest, True

        return None, False

    def run(self):
        """Run real-time scanning"""
        print("Camera scanning. Press 'c' to capture, 'q' to quit")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # Detect document
            doc_contour, is_detected = self.detect_document(frame)

            # Draw detection result
            if is_detected:
                cv2.drawContours(frame, [doc_contour], 0, (0, 255, 0), 2)
                cv2.putText(frame, 'Document detected (Press C to capture)',
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, 'No document detected',
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow('Document Scanner', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c') and is_detected:
                # Capture and process
                cv2.imwrite('scanned_document.jpg', frame)
                result = self.pipeline.process_image('scanned_document.jpg')

                print("\n" + "="*50)
                print("Extracted Text:")
                print(result['final_text'])
                print("="*50 + "\n")

        self.cap.release()
        cv2.destroyAllWindows()

# Usage
# scanner = RealtimeDocumentScanner(use_gpu=False)
# scanner.run()
```

### 6. Performance Optimization & Caching

```python
from ocr_pipeline import OCRPipeline
from config import GPU_CONFIG
import hashlib
import json
from pathlib import Path

class OptimizedOCRPipeline:
    def __init__(self, cache_dir: str = '.ocr_cache'):
        self.pipeline = OCRPipeline(config=GPU_CONFIG)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def get_file_hash(self, file_path: str) -> str:
        """Get SHA256 hash of file"""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    def process_with_cache(self, image_path: str, force_reprocess: bool = False):
        """Process with caching to avoid redundant work"""
        file_hash = self.get_file_hash(image_path)
        cache_file = self.cache_dir / f"{file_hash}.json"

        # Return cached result if available
        if cache_file.exists() and not force_reprocess:
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)

        # Process image
        result = self.pipeline.process_image(image_path)

        # Cache result
        if result['status'] == 'success':
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

        return result

    def clear_cache(self):
        """Clear all cached results"""
        import shutil
        shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir()
        print("Cache cleared")

# Usage
processor = OptimizedOCRPipeline(cache_dir='.ocr_cache')
result = processor.process_with_cache('document.jpg')
# Second time: returns cached result instantly
result2 = processor.process_with_cache('document.jpg')
```

### 7. Error Handling & Retry Logic

```python
from ocr_pipeline import OCRPipeline
from config import CPU_CONFIG
import time
from typing import Optional

class RobustOCRProcessor:
    def __init__(self, max_retries: int = 3):
        self.pipeline = OCRPipeline(config=CPU_CONFIG)
        self.max_retries = max_retries

    def process_with_retry(self, image_path: str) -> Optional[dict]:
        """Process with automatic retry on failure"""
        for attempt in range(1, self.max_retries + 1):
            try:
                print(f"Attempt {attempt}/{self.max_retries}: Processing {image_path}")
                result = self.pipeline.process_image(image_path)

                if result['status'] == 'success':
                    return result

                # Check confidence threshold
                confidence = result['statistics']['ocr']['average_confidence']
                if confidence < 0.5:
                    raise ValueError(f"Low confidence: {confidence}")

            except Exception as e:
                print(f"Error on attempt {attempt}: {e}")

                if attempt < self.max_retries:
                    # Wait before retrying (exponential backoff)
                    wait_time = 2 ** (attempt - 1)
                    print(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"Failed after {self.max_retries} attempts")
                    return None

        return None

    def process_with_fallback(self, image_path: str) -> dict:
        """Process with fallback options"""
        # Try primary processing
        result = self.process_with_retry(image_path)

        if result:
            return result

        # Fallback: lower confidence threshold
        print("Trying with lower confidence threshold...")
        custom_config = CPU_CONFIG
        custom_config.min_confidence_threshold = 0.3
        pipeline = OCRPipeline(config=custom_config)
        result = pipeline.process_image(image_path)

        return result

# Usage
processor = RobustOCRProcessor(max_retries=3)
result = processor.process_with_fallback('difficult_document.jpg')
```

## 🚀 Best Practices

1. **Preprocessing**: Always enable deskewing and contrast enhancement for scanned documents
2. **Confidence Thresholds**: Set higher thresholds (0.7+) for critical documents
3. **Batch Processing**: Use batch processing for efficiency with GPU
4. **Caching**: Cache results to avoid reprocessing identical documents
5. **Error Handling**: Implement retry logic for production systems
6. **Monitoring**: Log processing times and confidence scores
7. **GPU Usage**: Use GPU for production, CPU for development/testing
8. **Multi-language**: Always process both Arabic and English even if one language dominates
