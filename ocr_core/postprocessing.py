"""Post-processing and validation module for OCR results"""
import re
from typing import List, Dict
import logging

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
        """Fix dates missing slashes/dashes"""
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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test post-processor
    test_results = [
        type('Result', (), {
            'text': 'Hello Wörld',
            'confidence': 0.95,
            'language': 'en',
            'is_arabic': False
        })(),
        type('Result', (), {
            'text': 'مرحبا بك',
            'confidence': 0.75,
            'language': 'ar',
            'is_arabic': True
        })(),
    ]
    
    processed = OCRPostProcessor.process_results(test_results)
    print(f"✓ Processed {processed['quality_metrics']['total_blocks']} blocks")
    print(f"Valid: {processed['quality_metrics']['valid_blocks']}")
    print(f"Full text: {processed['full_text']}")
