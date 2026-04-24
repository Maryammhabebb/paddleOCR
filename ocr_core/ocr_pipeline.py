"""Main OCR Pipeline - Orchestrates all components"""
import cv2
import numpy as np
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Union, List
from dataclasses import asdict

from .config import OCRConfig, CPU_CONFIG
from .preprocessing import DocumentPreprocessor
from .ocr_engine import MultiLanguageOCREngine
from .postprocessing import OCRPostProcessor
from .document_handler import DocumentHandler
from .pp_structure_extractor import PPStructureExtractor

logger = logging.getLogger(__name__)

class OCRPipeline:
    """Production-grade OCR pipeline for document processing"""
    
    def __init__(self, config: OCRConfig = None, enable_table_detection: bool = True):
        """Initialize the pipeline"""
        self.config = config or CPU_CONFIG
        self.enable_table_detection = enable_table_detection
        
        self.preprocessor = DocumentPreprocessor()
        self.ocr_engine = MultiLanguageOCREngine(self.config)
        self.postprocessor = OCRPostProcessor()
        self.doc_handler = DocumentHandler()
        
        # Initialize table detection modules if enabled
        self.table_extractor = None
        
        if self.enable_table_detection:
            try:
                logger.info("Initializing PPStructureV3 for table detection...")
                use_gpu = bool(getattr(self.config, 'use_gpu', False))
                self.table_extractor = PPStructureExtractor(use_gpu=use_gpu)
                logger.info("✓ Table detection initialized")
            except Exception as e:
                logger.warning(f"Table detection initialization failed: {e}. Continuing without table detection.")
                self.enable_table_detection = False
        
        logger.info("OCR Pipeline initialized")
        logger.info(f"Configuration: Languages={self.config.languages}, "
                   f"Preprocessing={self.config.enable_denoising and self.config.enable_deskew}, "
                   f"Table Detection={self.enable_table_detection}")
    
    def process_document(self, file_path: str, 
                        save_processed: bool = False) -> Dict:
        """
        Process any document type (PDF, image, etc.)
        
        Args:
            file_path: Path to document (PDF, JPG, PNG, etc.)
            save_processed: Save preprocessed images
            
        Returns:
            Processing results for the document
        """
        file_path = Path(file_path)
        is_pdf = file_path.suffix.lower() == '.pdf'
        
        if is_pdf:
            logger.info(f"Processing PDF document: {file_path}")
            return self._process_pdf(str(file_path), save_processed)
        else:
            logger.info(f"Processing image document: {file_path}")
            return self.process_image(str(file_path), save_processed)
    
    def _process_pdf(self, pdf_path: str, save_processed: bool = False) -> Dict:
        """Process a PDF document (multi-page) - tries fast text extraction first"""
        start_time = time.time()
        
        try:
            # Step 1: Try fast text extraction (PyPDF2) - instant!
            logger.info(f"→ Attempting fast text extraction...")
            extracted_text = self.doc_handler.extract_text_from_pdf(pdf_path)
            
            # If extraction worked (has substantial text), use it
            if extracted_text and sum(len(t) for t in extracted_text.values()) > 100:
                logger.info("✓ Using extracted text (skipping slow OCR)")
                
                # Get page count for structure
                pages = self.doc_handler.process_multiple_pages(pdf_path)
                
                all_results = {
                    'status': 'success',
                    'document': {
                        'path': pdf_path,
                        'type': 'pdf',
                        'total_pages': len(pages),
                        'extraction_method': 'text_extraction'
                    },
                    'pages': [],
                    'combined_text': '',
                    'statistics': {
                        'total_blocks': 0,
                        'total_tables_detected': sum(p['table_count'] for p in pages),
                        'average_confidence': 1.0
                    }
                }
                
                # Build results from extracted text
                for page_num, text in extracted_text.items():
                    page_result = {
                        'page_number': page_num + 1,
                        'tables_detected': pages[page_num]['table_count'] if page_num < len(pages) else 0,
                        'text': text,
                        'blocks': len(text.split('\n')) if text else 0,
                        'confidence': 1.0,
                        'method': 'extraction'
                    }
                    all_results['pages'].append(page_result)
                    all_results['combined_text'] += text + "\n\n[PAGE BREAK]\n\n"
                    all_results['statistics']['total_blocks'] += page_result['blocks']
                
                elapsed = time.time() - start_time
                all_results['document']['processed_time_seconds'] = round(elapsed, 2)
                logger.info(f"✓ PDF processing complete in {elapsed:.2f}s (extraction method)")
                return all_results
            
            # Step 2: If extraction failed, fall back to OCR
            logger.info("⚠ Extraction insufficient, falling back to OCR...")
            pages = self.doc_handler.process_multiple_pages(pdf_path)
            
            all_results = {
                'status': 'success',
                'document': {
                    'path': pdf_path,
                    'type': 'pdf',
                    'total_pages': len(pages),
                    'extraction_method': 'ocr'
                },
                'pages': [],
                'combined_text': '',
                'statistics': {
                    'total_blocks': 0,
                    'total_tables_detected': 0,
                    'average_confidence': 0
                }
            }
            
            confidences = []
            total_blocks = 0
            
            for page_data in pages:
                logger.info(f"→ Processing page {page_data['page_number']}...")
                page_num = page_data['page_number']
                image = page_data['image']
                
                # Skip heavy preprocessing for PDFs (they're already clean)
                # More aggressive downsampling for speed
                height, width = image.shape[:2]
                if height > 1200 or width > 1200:
                    scale = min(1200/height, 1200/width)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    logger.info(f"  ↓ Downsizing: {width}x{height} → {new_width}x{new_height}")
                    image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
                
                if save_processed:
                    output_path = f"{Path(pdf_path).stem}_p{page_num}_processed.jpg"
                    cv2.imwrite(output_path, image)
                
                # OCR (skip preprocessing - PDFs are already clean)
                logger.info(f"  ∞ Running OCR...")
                ocr_results = self.ocr_engine.process_document(image)
                processed_results = self.postprocessor.process_results(ocr_results['all_text'])
                ocr_stats = self.ocr_engine.get_document_statistics(ocr_results)
                
                page_result = {
                    'page_number': page_num,
                    'tables_detected': page_data['table_count'],
                    'text': processed_results['full_text'],
                    'blocks': ocr_stats['total_blocks'],
                    'confidence': ocr_stats['average_confidence'],
                    'method': 'ocr'
                }
                
                all_results['pages'].append(page_result)
                all_results['combined_text'] += processed_results['full_text'] + "\n\n[PAGE BREAK]\n\n"
                total_blocks += ocr_stats['total_blocks']
                confidences.append(ocr_stats['average_confidence'])
                
                # Force garbage collection between pages to prevent memory buildup
                import gc
                gc.collect()
            
            # Update statistics
            all_results['statistics']['total_blocks'] = total_blocks
            all_results['statistics']['total_tables_detected'] = sum(p['table_count'] for p in pages)
            if confidences:
                all_results['statistics']['average_confidence'] = round(sum(confidences) / len(confidences), 3)
            
            all_results['document']['processed_time_seconds'] = round(time.time() - start_time, 2)
            logger.info(f"✓ PDF processing complete in {all_results['document']['processed_time_seconds']}s (OCR method)")
            
            return all_results
            
        except Exception as e:
            logger.error(f"PDF processing error: {e}", exc_info=True)
            return {
                'status': 'error',
                'error': str(e),
                'document': {'path': pdf_path, 'type': 'pdf'}
            }
    
    def process_image(self, image_path: str, 
                     save_processed: bool = False) -> Dict:
        """Process a single image through the complete pipeline"""
        
        logger.info(f"Processing: {image_path}")
        start_time = time.time()
        
        try:
            # Step 1: Preprocess
            logger.info("→ Preprocessing document...")
            image = self.preprocessor.process_document(image_path, self.config)
            logger.info(f"→ Image dimensions after preprocessing: {image.shape[1]}x{image.shape[0]} (NO RESIZING - preserving full quality)")
            
            if save_processed:
                output_path = Path(image_path).stem + "_processed.jpg"
                cv2.imwrite(output_path, image)
                logger.info(f"  Saved processed image: {output_path}")
            
            # Step 2: Extract tables if enabled
            tables_output = []
            if self.enable_table_detection:
                logger.info("→ Detecting and extracting tables...")
                tables_output = self._extract_tables(image)

                # Fallback: PPStructure may miss tables after heavy preprocessing.
                # Retry detection on the original image if no tables were found.
                if not tables_output:
                    original_image = cv2.imread(str(image_path))
                    if original_image is not None:
                        logger.info("→ No tables on preprocessed image, retrying on original image...")
                        tables_output = self._extract_tables(original_image)
                    else:
                        logger.warning("Could not load original image for table detection fallback")
            
            # Step 3: OCR
            logger.info("→ Running OCR...")
            ocr_results = self.ocr_engine.process_document(image)
            
            # Step 3: Post-process
            logger.info("→ Post-processing results...")
            processed_results = self.postprocessor.process_results(ocr_results['all_text'])
            
            # Step 4: Collect statistics
            ocr_stats = self.ocr_engine.get_document_statistics(ocr_results)
            
            # Step 5: Check confidence
            avg_confidence = ocr_stats['average_confidence']
            logger.info(f"✓ OCR completed with average confidence: {avg_confidence:.3f}")
            # Note: Skipping aggressive retry - preserving original quality over confidence attempts
            
            elapsed = time.time() - start_time
            
            # Prepare final output
            output = {
                'status': 'success',
                'document': {
                    'path': str(image_path),
                    'processed_time_seconds': round(elapsed, 2)
                },
                'tables': tables_output,
                'raw_ocr': {
                    'arabic_results': [r.to_dict() for r in ocr_results['ar']],
                    'english_results': [r.to_dict() for r in ocr_results['en']],
                },
                'processed': processed_results,
                'statistics': {
                    'ocr': ocr_stats,
                    'quality': processed_results['quality_metrics'],
                    'tables_detected': len(tables_output)
                },
                'final_text': processed_results['full_text'],
                'retry_count': 0
            }
            
            logger.info(f"✓ Processing complete in {elapsed:.2f}s")
            return output
            
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            return {
                'status': 'error',
                'error': str(e),
                'document': {'path': str(image_path)}
            }
    
    
    def _extract_tables(self, image: np.ndarray, page_num: int = 1) -> List[Dict]:
        """
        Extract tables from image using PPStructureV3
        
        Args:
            image: Input image
            page_num: Page number for metadata
            
        Returns:
            List of extracted table dictionaries
        """
        if self.table_extractor is None:
            logger.warning("Table extraction modules not initialized")
            return []
        
        try:
            logger.info("  → Detecting and extracting table structures with PPStructureV3...")
            table_structures = self.table_extractor.detect_and_extract_tables(image)
            
            if not table_structures:
                logger.info("  → No tables detected")
                return []
            
            logger.info(f"  → Found {len(table_structures)} table(s)")
            
            # Convert PPStructure output to normalized schema used by the pipeline.
            tables_output = []
            
            for table_structure in table_structures:
                logger.info(f"  → Processing table {table_structure.table_id}...")

                headers = table_structure.headers if table_structure.headers else (table_structure.rows[0] if table_structure.rows else [])
                rows = table_structure.rows[1:] if table_structure.rows else []

                non_empty_cells = sum(1 for row in table_structure.rows for cell in row if str(cell).strip())
                total_cells = table_structure.num_rows * table_structure.num_cols

                normalized = {
                    'table_id': table_structure.table_id,
                    'element_type': 'table',
                    'page_number': page_num,
                    'table_data': {
                        'headers': headers,
                        'rows': rows,
                        'shape': [table_structure.num_rows, table_structure.num_cols]
                    },
                    'structure': {
                        'num_rows': table_structure.num_rows,
                        'num_cols': table_structure.num_cols,
                        'bbox': list(table_structure.bbox),
                        'confidence': table_structure.confidence
                    },
                    'metadata': {
                        'table_id': table_structure.table_id,
                        'page_number': page_num,
                        'total_cells': total_cells,
                        'extracted_cells': len(table_structure.cells),
                        'non_empty_cells': non_empty_cells,
                        'average_confidence': (
                            sum(c.confidence for c in table_structure.cells) / len(table_structure.cells)
                            if table_structure.cells else 0.0
                        )
                    }
                }
                tables_output.append(normalized)
                
                logger.info(
                    f"  ✓ Table extracted: {table_structure.num_rows}x{table_structure.num_cols} "
                    f"({len(table_structure.cells)} cells), confidence={table_structure.confidence:.3f}"
                )
            
            logger.info(f"✓ Table extraction complete: {len(tables_output)} table(s)")
            return tables_output
            
        except Exception as e:
            logger.error(f"Table extraction failed: {e}", exc_info=True)
            return []
    
    def _process_image_enhanced(self, image_path: str, original_image: np.ndarray,
                                original_results: Dict, original_stats: Dict) -> Optional[Dict]:
        """
        Apply aggressive preprocessing if OCR confidence is low
        
        Args:
            image_path: Path to original image
            original_image: The preprocessed image that resulted in low confidence
            original_results: Original OCR results
            original_stats: Original statistics
            
        Returns:
            Enhanced result if confidence improved, None otherwise
        """
        try:
            logger.info("  → Applying AGGRESSIVE preprocessing...")
            
            # Start fresh - skip previous preprocessing
            original_file_image = cv2.imread(str(image_path))
            if original_file_image is None:
                return None
            
            enhanced_image = original_file_image.copy()
            
            # 1. Upscale if image is small (to help with text clarity)
            h, w = enhanced_image.shape[:2]
            if min(h, w) < 600:
                scale = min(900/h, 900/w) if min(h, w) > 0 else 1
                new_h = int(h * scale)
                new_w = int(w * scale)
                logger.info(f"    • Upscaling: {w}x{h} → {new_w}x{new_h}")
                enhanced_image = cv2.resize(enhanced_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            
            # 2. Convert to LAB and enhance L channel aggressively
            lab = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE multiple times for extreme contrast
            clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(4, 4))
            l = clahe.apply(l)
            l = clahe.apply(l)  # Apply twice
            enhanced_image = cv2.merge([l, a, b])
            enhanced_image = cv2.cvtColor(enhanced_image, cv2.COLOR_LAB2BGR)
            logger.debug("    • Applied aggressive CLAHE (2x)")
            
            # 3. Strong bilateral filter for edge-preserving denoising
            enhanced_image = cv2.bilateralFilter(enhanced_image, 20, 120, 120)
            logger.debug("    • Applied bilateral denoising")
            
            # 4. Sharpen the image to enhance text edges
            kernel_sharp = np.array([[-1,-1,-1],
                                   [-1, 9,-1],
                                   [-1,-1,-1]])
            enhanced_image = cv2.filter2D(enhanced_image, -1, kernel_sharp)
            logger.debug("    • Applied sharpening filter")
            
            # 5. Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            enhanced_image = cv2.morphologyEx(enhanced_image, cv2.MORPH_CLOSE, kernel, iterations=1)
            enhanced_image = cv2.morphologyEx(enhanced_image, cv2.MORPH_OPEN, kernel, iterations=1)
            logger.debug("    • Applied morphological operations")
            
            # 6. Final contrast adjustment
            enhanced_image = cv2.convertScaleAbs(enhanced_image)
            alpha = 1.8  # Contrast
            beta = 20    # Brightness
            enhanced_image = cv2.convertScaleAbs(enhanced_image * alpha + beta)
            logger.debug("    • Applied final contrast adjustment")
            
            # 7. Run OCR on enhanced image
            logger.info("  → Re-running OCR on aggressive-enhanced image...")
            enhanced_results = self.ocr_engine.process_document(enhanced_image)
            enhanced_stats = self.ocr_engine.get_document_statistics(enhanced_results)
            
            # Compare results
            original_conf = original_stats['average_confidence']
            enhanced_conf = enhanced_stats['average_confidence']
            
            # Need at least 5% improvement to be worth using
            improvement = enhanced_conf - original_conf
            logger.info(f"  → Confidence: {original_conf:.3f} → {enhanced_conf:.3f} (Δ {improvement:+.3f})")
            
            if improvement > 0.05:
                logger.info(f"✓ Enhanced processing significantly better! Using improved result.")
                
                processed_results = self.postprocessor.process_results(enhanced_results['all_text'])
                
                output = {
                    'status': 'success',
                    'document': {
                        'path': str(image_path),
                        'processed_time_seconds': 0  # Will be set by caller
                    },
                    'raw_ocr': {
                        'arabic_results': [r.to_dict() for r in enhanced_results['ar']],
                        'english_results': [r.to_dict() for r in enhanced_results['en']],
                    },
                    'processed': processed_results,
                    'statistics': {
                        'ocr': enhanced_stats,
                        'quality': processed_results['quality_metrics']
                    },
                    'final_text': processed_results['full_text'],
                    'retry_count': 1,
                    'retry_notes': f'Improved: {original_conf:.3f} → {enhanced_conf:.3f}'
                }
                return output
            else:
                logger.info(f"⚠ Enhanced processing didn't improve enough. Using original (Δ {improvement:+.3f})")
                return None
                
        except Exception as e:
            logger.warning(f"Enhanced processing failed: {e}")
            return None
    
    def process_batch(self, image_paths: list, 
                     save_results: bool = True) -> Dict:
        """Process multiple images"""
        logger.info(f"Processing batch of {len(image_paths)} images")
        
        results = {
            'total_documents': len(image_paths),
            'successful': 0,
            'failed': 0,
            'average_confidence': 0,
            'documents': []
        }
        
        confidences = []
        
        for image_path in image_paths:
            result = self.process_image(image_path)
            results['documents'].append(result)
            
            if result['status'] == 'success':
                results['successful'] += 1
                if 'statistics' in result and 'ocr' in result['statistics']:
                    avg_conf = result['statistics']['ocr'].get('average_confidence', 0)
                    if avg_conf > 0:
                        confidences.append(avg_conf)
            else:
                results['failed'] += 1
        
        if confidences:
            results['average_confidence'] = round(sum(confidences) / len(confidences), 3)
        
        if save_results:
            self._save_results(results)
        
        return results
    
    def _save_results(self, results: Dict, output_file: str = 'ocr_results.json'):
        """Save results to JSON file"""
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            logger.info(f"Results saved to {output_file}")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
    
    def get_pipeline_info(self) -> Dict:
        """Get pipeline configuration and capabilities"""
        return {
            'pipeline_version': '1.0.0',
            'languages_supported': self.config.languages,
            'features': {
                'preprocessing': {
                    'denoising': self.config.enable_denoising,
                    'deskewing': self.config.enable_deskew,
                    'contrast_enhancement': self.config.enable_contrast_enhancement,
                    'watermark_detection': self.config.watermark_removal,
                },
                'ocr': {
                    'multi_language': True,
                    'arabic_support': 'ar' in self.config.languages,
                    'english_support': 'en' in self.config.languages,
                    'table_detection': self.config.detect_tables,
                    'signature_detection': self.config.detect_signatures,
                },
                'postprocessing': {
                    'text_validation': True,
                    'error_correction': True,
                    'quality_metrics': True,
                }
            },
            'configuration': asdict(self.config)
        }


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Example usage
    pipeline = OCRPipeline()
    
    print("\n" + "="*60)
    print("OCR PIPELINE INFORMATION")
    print("="*60)
    
    info = pipeline.get_pipeline_info()
    print(f"Version: {info['pipeline_version']}")
    print(f"Languages: {info['languages_supported']}")
    print(f"Features: {json.dumps(info['features'], indent=2)}")
