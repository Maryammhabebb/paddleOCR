"""Core OCR engine with multi-language support"""
import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import logging
import time

from .config import OCRConfig

logger = logging.getLogger(__name__)

@dataclass
class OCRResult:
    """Structured OCR result"""
    text: str
    confidence: float
    bbox: List[Tuple[float, float]]  # Bounding box coordinates
    language: str
    is_arabic: bool
    
    def to_dict(self) -> Dict:
        return {
            'text': self.text,
            'confidence': round(self.confidence, 3),
            'bbox': self.bbox,
            'language': self.language,
            'is_arabic': self.is_arabic
        }

class MultiLanguageOCREngine:
    """OCR engine supporting Arabic, English, and multiple languages"""
    
    def __init__(self, config: OCRConfig = None):
        """Initialize OCR engine"""
        from .config import CPU_CONFIG
        if config is None:
            config = CPU_CONFIG
        
        self.config = config
        self._init_models()
        logger.info(f"OCR Engine initialized with languages: {config.languages}")
    
    def _init_models(self):
        """Initialize PaddleOCR models for each language"""
        self.models = {}
        device = getattr(self.config, 'device', 'cpu')
        models_root = None

        # Avoid online model source checks on every startup when using cached models.
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

        # Paddle 3.x on Windows can hit oneDNN/PIR runtime issues for OCR detection.
        # Keep inference on the more stable path for this project.
        os.environ["FLAGS_use_mkldnn"] = "0"
        os.environ["FLAGS_enable_pir_api"] = "0"
        os.environ["FLAGS_enable_pir_in_executor"] = "0"

        # For offline deployment, set PADDLE_HOME to the local Paddle cache root.
        # PaddleOCR expects cached models under <PADDLE_HOME>/official_models/.
        if self.config.model_dir:
            model_dir = Path(self.config.model_dir).resolve()
            paddle_home = model_dir.parent if model_dir.name == "official_models" else model_dir
            models_root = paddle_home / "official_models"
            os.environ["PADDLE_HOME"] = str(paddle_home)
            logger.info(f"Setting PADDLE_HOME to: {paddle_home}")

        # Import PaddleOCR only after runtime flags are set.
        from paddleocr import PaddleOCR
        
        for lang in self.config.languages:
            try:
                logger.info(f"Loading model for language: {lang}")
                # Initialize with minimal parameters to avoid API conflicts
                # Note: use_angle_cls and use_textline_orientation are mutually exclusive
                # and can cause errors with newer PaddleOCR versions, so we omit them
                ocr_kwargs = {
                    'device': device,
                }

                if models_root is not None:
                    recognition_model = (
                        'arabic_PP-OCRv5_mobile_rec'
                        if lang == 'ar'
                        else 'en_PP-OCRv5_mobile_rec'
                    )
                    ocr_kwargs.update({
                        'doc_orientation_classify_model_name': 'PP-LCNet_x1_0_doc_ori',
                        'doc_orientation_classify_model_dir': str(models_root / 'PP-LCNet_x1_0_doc_ori'),
                        'doc_unwarping_model_name': 'UVDoc',
                        'doc_unwarping_model_dir': str(models_root / 'UVDoc'),
                        'textline_orientation_model_name': 'PP-LCNet_x1_0_textline_ori',
                        'textline_orientation_model_dir': str(models_root / 'PP-LCNet_x1_0_textline_ori'),
                        'text_detection_model_name': 'PP-OCRv5_server_det',
                        'text_detection_model_dir': str(models_root / 'PP-OCRv5_server_det'),
                        'text_recognition_model_name': recognition_model,
                        'text_recognition_model_dir': str(models_root / recognition_model),
                    })
                else:
                    ocr_kwargs['lang'] = lang

                # PaddleOCR 3.x + Paddle 3.3 on Windows CPU can fail in oneDNN/PIR.
                # Disabling MKLDNN/CINN forces the stable Paddle run mode.
                if str(device).lower().startswith('cpu'):
                    ocr_kwargs['enable_mkldnn'] = False
                    ocr_kwargs['enable_cinn'] = False

                ocr = PaddleOCR(**ocr_kwargs)
                self.models[lang] = ocr
                logger.info(f"✓ Model loaded for {lang}")
            except Exception as e:
                logger.error(f"Failed to load model for {lang}: {e}")
    
    def extract_text(self, image: np.ndarray, lang: str) -> List[OCRResult]:
        """Extract text from image for specific language"""
        if lang not in self.models:
            logger.warning(f"Model for {lang} not available")
            return []
        
        try:
            start_time = time.time()
            result = self.models[lang].predict(image)
            elapsed = time.time() - start_time
            
            if result is None or len(result) == 0:
                logger.debug(f"No OCR result returned for {lang}")
                return []
            
            # Parse results from new API format:
            # result = [{'rec_texts': [...], 'rec_scores': [...], 'dt_polys': [...], ...}]
            ocr_results = []
            
            for page_result in result:
                # PaddleOCR may return plain dicts or OCRResult-like mapping objects.
                if not hasattr(page_result, 'get'):
                    continue

                texts = page_result.get('rec_texts', [])
                scores = page_result.get('rec_scores', [])
                polys = page_result.get('dt_polys', [])
                
                # Match texts with scores and bounding boxes
                for text, score, bbox in zip(texts, scores, polys):
                    try:
                        confidence = float(score)
                        
                        # Filter by confidence threshold
                        if confidence < self.config.min_confidence_threshold:
                            continue
                        
                        # Convert bbox to list format
                        if hasattr(bbox, 'tolist'):
                            bbox_list = bbox.tolist()
                        else:
                            bbox_list = list(bbox)
                        
                        result_obj = OCRResult(
                            text=str(text),
                            confidence=confidence,
                            bbox=bbox_list,
                            language=lang,
                            is_arabic=lang == 'ar'
                        )
                        ocr_results.append(result_obj)
                    except (ValueError, TypeError) as e:
                        logger.debug(f"Error parsing result: {e}")
                        continue
            
            logger.debug(f"Extracted {len(ocr_results)} text blocks in {elapsed:.2f}s for {lang}")
            return ocr_results
            
        except Exception as e:
            logger.error(f"OCR error for {lang}: {e}", exc_info=True)
            return []
    
    def process_document(self, image: np.ndarray) -> Dict:
        """Process document with all configured languages"""
        results = {
            'ar': self.extract_text(image, 'ar'),
            'en': self.extract_text(image, 'en'),
            'all_text': [],
            'raw_results': []
        }
        
        # Combine all results maintaining language info
        for lang in ['ar', 'en']:
            results['all_text'].extend(results[lang])
            for ocr_result in results[lang]:
                results['raw_results'].append(ocr_result.to_dict())
        
        # Sort by vertical position (top to bottom)
        results['all_text'] = sorted(
            results['all_text'], 
            key=lambda r: min([coord[1] for coord in r.bbox])
        )
        
        return results
    
    def get_full_text(self, results: Dict) -> str:
        """Extract full text from OCR results"""
        text_blocks = [result.text for result in results['all_text']]
        
        # Join with appropriate spacing
        # For Arabic RTL text with English LTR, join with space
        return ' '.join(text_blocks)
    
    def get_document_statistics(self, results: Dict) -> Dict:
        """Get statistics about OCR extraction"""
        all_results = results['all_text']
        
        if not all_results:
            return {
                'total_blocks': 0,
                'average_confidence': 0,
                'arabic_blocks': 0,
                'english_blocks': 0,
                'high_confidence': 0
            }
        
        confidences = [r.confidence for r in all_results]
        arabic_count = sum(1 for r in all_results if r.is_arabic)
        english_count = len(all_results) - arabic_count
        high_conf_count = sum(1 for r in all_results if r.confidence > 0.8)
        
        return {
            'total_blocks': len(all_results),
            'average_confidence': round(np.mean(confidences), 3),
            'min_confidence': round(min(confidences), 3),
            'max_confidence': round(max(confidences), 3),
            'arabic_blocks': arabic_count,
            'english_blocks': english_count,
            'high_confidence_blocks': high_conf_count,
            'confidence_distribution': {
                'low': sum(1 for c in confidences if c < 0.5),
                'medium': sum(1 for c in confidences if 0.5 <= c < 0.8),
                'high': high_conf_count
            }
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test OCR engine
    from preprocessing import DocumentPreprocessor
    
    try:
        # Load and preprocess image
        image = DocumentPreprocessor.load_image("test_mix.jpg")
        image = DocumentPreprocessor.enhance_contrast(image)
        
        # Run OCR
        engine = MultiLanguageOCREngine()
        results = engine.process_document(image)
        
        print("\n✓ OCR Complete")
        print(f"Total blocks extracted: {len(results['all_text'])}")
        
        # Print statistics
        stats = engine.get_document_statistics(results)
        print(f"\nStatistics:")
        print(f"  Average confidence: {stats['average_confidence']}")
        print(f"  Arabic blocks: {stats['arabic_blocks']}")
        print(f"  English blocks: {stats['english_blocks']}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
