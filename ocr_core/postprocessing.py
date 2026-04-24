"""Post-processing, validation, and text formatting module for OCR results"""
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Union

logger = logging.getLogger(__name__)

class OCRPostProcessor:
    """Post-process and validate OCR results"""
    
    # Common OCR errors pattern dictionary
    COMMON_CORRECTIONS = {
        # Arabic common OCR mistakes
        'ق': 'ق',  # Arabic Qaf variations
        'ه': 'ه',  # Arabic Ha variations
        '|': 'I',  # Pipe to I
        '0': 'O',  # Zero to O
        '1': 'l',  # One to lowercase L
        '5': 'S',  # Five to S
        '8': 'B',  # Eight to B
    }
    
    @staticmethod
    def fix_dates_and_numbers(text: str) -> str:
        """Fix dates missing slashes/dashes (handles both Arabic and English numerals)"""
        # Pattern 1: Two 4-digit Arabic years without separator (YYYYYYYY → YYYY/YYYY)
        text = re.sub(r'([٢٠-٩]{4})([٢٠-٩]{4})', r'\1/\2', text)
        
        # Pattern 2: Two 4-digit English years without separator (YYYYYYYY → YYYY/YYYY)
        text = re.sub(r'(20[0-9]{2})(20[0-9]{2})', r'\1/\2', text)
        
        # Pattern 3: Fix dates like "٢٠٢٥١٠١" → "٢٠٢٥/١٠/١"
        text = re.sub(r'(٢٠\d{2})(\d{2})(\d{1,2})([^٠-٩]|$)', r'\1/\2/\3\4', text)
        
        # Pattern 4: English dates like "20251010" → "2025/10/10"
        text = re.sub(r'(20\d{2})(\d{2})(\d{2})([^0-9]|$)', r'\1/\2/\3\4', text)
        
        return text
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Basic text cleaning"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common OCR artifacts
        text = re.sub(r'[^\w\s\u0600-\u06FF\u0750-\u077F.,-]', '', text)  # Keep Arabic ranges
        
        # Fix dates
        text = OCRPostProcessor.fix_dates_and_numbers(text)
        
        return text.strip()
    
    @staticmethod
    def fix_common_ocr_errors(text: str, language: str = 'en') -> str:
        """Fix common OCR mistakes based on language"""
        fixed_text = text
        
        if language == 'ar':
            # Arabic-specific corrections
            fixed_text = OCRPostProcessor._fix_arabic_text(fixed_text)
        elif language == 'en':
            # English-specific corrections
            fixed_text = OCRPostProcessor._fix_english_text(fixed_text)
        
        return fixed_text
    
    @staticmethod
    def _fix_arabic_text(text: str) -> str:
        """Fix common Arabic OCR errors"""
        corrections = {
            'لا': 'لا',  # Lam-Alef
            'ً': '',  # Remove diacritics if needed
            'ٌ': '',
            'ٍ': '',
        }
        
        for old, new in corrections.items():
            text = text.replace(old, new)
        
        return text
    
    @staticmethod
    def _fix_english_text(text: str) -> str:
        """Fix common English OCR errors"""
        corrections = {
            'rn': 'm',  # Common: 'rn' misread as 'm'
            '||': 'H',  # Two pipes as H
            'l0': '10',  # Lowercase L and zero
        }
        
        # More conservative approach - only fix obvious cases
        for old, new in corrections.items():
            if old in text and text.count(old) < 2:  # Very few occurrences
                text = text.replace(old, new)
        
        return text
    
    @staticmethod
    def validate_result(text: str, confidence: float, 
                       language: str = 'en') -> Dict:
        """Validate OCR result"""
        validation_result = {
            'is_valid': True,
            'confidence_ok': confidence >= 0.5,
            'has_content': len(text.strip()) > 0,
            'text_quality': 'good' if confidence > 0.8 else 'medium' if confidence > 0.5 else 'low',
            'warnings': []
        }
        
        # Check for empty or very short text
        if len(text.strip()) < 2:
            validation_result['is_valid'] = False
            validation_result['warnings'].append("Text too short")
        
        # Check confidence
        if confidence < 0.3:
            validation_result['warnings'].append(f"Low confidence: {confidence:.2f}")
        
        # Language-specific validation
        if language == 'ar':
            if not OCRPostProcessor._has_arabic_chars(text):
                validation_result['warnings'].append("Expected Arabic text but found mostly non-Arabic")
                validation_result['is_valid'] = False
        
        elif language == 'en':
            if OCRPostProcessor._has_suspicious_english_patterns(text):
                validation_result['warnings'].append("Suspicious character patterns detected")
        
        return validation_result
    
    @staticmethod
    def _has_arabic_chars(text: str) -> bool:
        """Check if text contains Arabic characters"""
        arabic_pattern = r'[\u0600-\u06FF\u0750-\u077F]'
        return bool(re.search(arabic_pattern, text))
    
    @staticmethod
    def _has_suspicious_english_patterns(text: str) -> bool:
        """Check for suspicious patterns in English text"""
        # Too many repeated characters
        if re.search(r'(.)\1{4,}', text):
            return True
        
        # Very high number of special characters
        special_count = sum(1 for c in text if not c.isalnum() and not c.isspace())
        if special_count / len(text) > 0.3 if text else False:
            return True
        
        return False
    
    @staticmethod
    def process_results(ocr_results: List) -> Dict:
        """Process and validate all OCR results"""
        processed = {
            'valid_results': [],
            'invalid_results': [],
            'full_text': '',
            'quality_metrics': {
                'total_blocks': len(ocr_results),
                'valid_blocks': 0,
                'average_confidence': 0,
                'text_quality_distribution': {
                    'good': 0,
                    'medium': 0,
                    'low': 0
                }
            }
        }
        
        if not ocr_results:
            return processed
        
        confidences = []
        
        for result in ocr_results:
            # Clean text
            cleaned_text = OCRPostProcessor.clean_text(result.text)
            
            # Fix language-specific errors
            fixed_text = OCRPostProcessor.fix_common_ocr_errors(
                cleaned_text,
                language=result.language
            )
            
            # Validate
            validation = OCRPostProcessor.validate_result(
                fixed_text,
                result.confidence,
                language=result.language
            )
            
            # Create processed result
            processed_result = {
                'original_text': result.text,
                'cleaned_text': fixed_text,
                'confidence': result.confidence,
                'language': result.language,
                'is_valid': validation['is_valid'],
                'quality': validation['text_quality'],
                'warnings': validation['warnings']
            }
            
            if validation['is_valid']:
                processed['valid_results'].append(processed_result)
                processed['quality_metrics']['valid_blocks'] += 1
                processed['quality_metrics']['text_quality_distribution'][validation['text_quality']] += 1
            else:
                processed['invalid_results'].append(processed_result)
            
            confidences.append(result.confidence)
        
        # Calculate metrics
        if confidences:
            processed['quality_metrics']['average_confidence'] = round(
                sum(confidences) / len(confidences), 3
            )
        
        # Build full text from valid results
        valid_texts = [r['cleaned_text'] for r in processed['valid_results']]
        processed['full_text'] = ' '.join(valid_texts)
        
        logger.info(f"Processed {len(ocr_results)} results: "
                   f"{processed['quality_metrics']['valid_blocks']} valid")
        
        return processed


# ============================================================================
# TEXT FORMATTING AND EXTRACTION UTILITIES (consolidated from extract_text.py)
# ============================================================================

def format_text_for_readability(text: str, max_line_length: int = 90) -> str:
    """Format extracted text with proper line breaks for readability"""
    text = re.sub(r'\s+', ' ', text).strip()
    sentences = re.split(r'(?<=[.!?])\s+|(?<=[:])\s+', text)
    
    formatted_lines = []
    current_paragraph = []
    current_length = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        if len(sentence) > max_line_length:
            words = sentence.split()
            line = ""
            for word in words:
                if len(line) + len(word) + 1 <= max_line_length:
                    line += word + " "
                else:
                    if line.strip():
                        formatted_lines.append(line.strip())
                    line = word + " "
            if line.strip():
                formatted_lines.append(line.strip())
        else:
            if current_length + len(sentence) + 1 > max_line_length:
                if current_paragraph:
                    formatted_lines.append(" ".join(current_paragraph))
                current_paragraph = [sentence]
                current_length = len(sentence)
            else:
                current_paragraph.append(sentence)
                current_length += len(sentence) + 1
    
    if current_paragraph:
        formatted_lines.append(" ".join(current_paragraph))
    
    return "\n\n".join(formatted_lines)


def extract_text_from_json(json_file: str, output_file: str = None, format_output: bool = True) -> str:
    """Extract text from OCR results JSON file"""
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        # Try different text field locations
        if 'final_text' in results:
            text = results['final_text']
        elif 'combined_text' in results:
            text = results['combined_text']
        elif 'processed' in results and 'full_text' in results['processed']:
            text = results['processed']['full_text']
        else:
            text = ""
            for key in results.keys():
                if isinstance(results[key], str) and len(results[key]) > 100:
                    text = results[key]
                    break
        
        if not text:
            logger.warning("No text field found in JSON results")
            return ""
        
        if format_output:
            text = format_text_for_readability(text)
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(text)
            logger.info(f"Text saved to: {output_file}")
        
        return text
    except Exception as e:
        logger.error(f"Failed to extract text: {e}")
        return ""


def compare_texts(original_file: str, extracted_file: str, output_file: str = None) -> Dict:
    """Compare original text with extracted text"""
    try:
        with open(original_file, 'r', encoding='utf-8') as f:
            original = f.read()
        with open(extracted_file, 'r', encoding='utf-8') as f:
            extracted = f.read()
        
        original_lines = original.strip().split('\n')
        extracted_lines = extracted.strip().split('\n')
        
        comparison = {
            'original_length': len(original),
            'extracted_length': len(extracted),
            'original_lines': len(original_lines),
            'extracted_lines': len(extracted_lines),
            'character_difference': abs(len(original) - len(extracted)),
            'line_difference': abs(len(original_lines) - len(extracted_lines)),
            'match_percentage': round((min(len(original), len(extracted)) / max(len(original), len(extracted)) * 100), 2) if max(len(original), len(extracted)) > 0 else 0
        }
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(comparison, f, ensure_ascii=False, indent=2)
            logger.info(f"Comparison report saved to: {output_file}")
        
        return comparison
    except Exception as e:
        logger.error(f"Failed to compare texts: {e}")
        return {}


# ============================================================================
# RESULTS FORMATTING UTILITIES (consolidated from results_formatter.py)
# ============================================================================

class ResultsFormatter:
    """Format and filter OCR results for clean output"""
    
    CONFIDENCE_THRESHOLD = 0.9
    
    @staticmethod
    def extract_high_confidence(ocr_results: Dict, threshold: float = 0.9) -> Dict:
        """Extract only high-confidence results"""
        high_conf = {
            'metadata': {'threshold': threshold, 'total_results': 0, 'high_confidence_results': 0},
            'documents': []
        }
        
        for doc in ocr_results.get('documents', []):
            if doc['status'] != 'success':
                continue
            
            doc_results = {
                'path': doc['document']['path'],
                'total_blocks': 0,
                'high_confidence_blocks': 0,
                'text_blocks': [],
                'method': 'unknown'
            }
            
            # Case 1: Image with OCR results
            if 'raw_ocr' in doc:
                doc_results['method'] = 'ocr'
                all_results = doc['raw_ocr'].get('arabic_results', []) + doc['raw_ocr'].get('english_results', [])
                
                for result in all_results:
                    conf = result.get('confidence', 0)
                    high_conf['metadata']['total_results'] += 1
                    doc_results['total_blocks'] += 1
                    
                    if conf >= threshold:
                        text = OCRPostProcessor.fix_dates_and_numbers(result.get('text', ''))
                        doc_results['text_blocks'].append({
                            'text': text,
                            'confidence': conf,
                            'language': result.get('language', 'unknown')
                        })
                        high_conf['metadata']['high_confidence_results'] += 1
                        doc_results['high_confidence_blocks'] += 1
            
            # Case 2: PDF with extracted text
            elif 'combined_text' in doc:
                doc_results['method'] = 'text_extraction'
                text = doc.get('combined_text', '')
                if text:
                    fixed_text = OCRPostProcessor.fix_dates_and_numbers(text)
                    doc_results['text_blocks'].append({
                        'text': fixed_text,
                        'confidence': 0.99,
                        'method': 'text_extraction'
                    })
                    high_conf['metadata']['total_results'] += 1
                    high_conf['metadata']['high_confidence_results'] += 1
                    doc_results['total_blocks'] = 1
                    doc_results['high_confidence_blocks'] = 1
            
            if doc_results['text_blocks']:
                high_conf['documents'].append(doc_results)
        
        return high_conf
    
    @staticmethod
    def format_clean_text(high_conf_results: Dict, include_confidence: bool = False, simple: bool = False) -> str:
        """Format high-confidence results as clean readable text"""
        lines = []
        
        if simple:
            for doc in high_conf_results['documents']:
                for block in doc['text_blocks']:
                    text = block['text']
                    if include_confidence:
                        lines.append(f"{text} [{block['confidence']:.2f}]")
                    else:
                        lines.append(text)
        else:
            for doc in high_conf_results['documents']:
                lines.append(f"\n{'='*80}")
                lines.append(f"FILE: {doc['path']}")
                lines.append(f"High Confidence: {doc['high_confidence_blocks']}/{doc['total_blocks']}")
                lines.append(f"{'='*80}\n")
                
                for block in doc['text_blocks']:
                    text = block['text']
                    if include_confidence:
                        lines.append(f"{text} [{block['confidence']:.2f}]")
                    else:
                        lines.append(text)
        
        return "\n".join(lines)
    
    @staticmethod
    def save_high_confidence_results(ocr_results: Dict, output_dir: str = "batch_results", threshold: float = 0.9):
        """Save high-confidence results to files"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        high_conf = ResultsFormatter.extract_high_confidence(ocr_results, threshold)
        
        # Save as JSON
        json_file = output_path / f"high_confidence_{int(threshold*100)}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(high_conf, f, ensure_ascii=False, indent=2)
        logger.info(f"✓ Saved: {json_file}")
        
        # Save as clean text
        clean_text = ResultsFormatter.format_clean_text(high_conf, simple=True)
        txt_file = output_path / f"high_confidence_{int(threshold*100)}.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(clean_text)
        logger.info(f"✓ Saved: {txt_file}")
        
        # Save detailed text
        detailed_text = ResultsFormatter.format_clean_text(high_conf, include_confidence=True, simple=False)
        detail_file = output_path / f"high_confidence_{int(threshold*100)}_detailed.txt"
        with open(detail_file, 'w', encoding='utf-8') as f:
            f.write(detailed_text)
        logger.info(f"✓ Saved: {detail_file}")
        
        total = high_conf['metadata']['total_results']
        high = high_conf['metadata']['high_confidence_results']
        pct = (high / total * 100) if total > 0 else 0
        print(f"\n📊 High Confidence Results (>{threshold*100:.0f}%): {high}/{total} ({pct:.1f}%)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("✓ Postprocessing module ready")
