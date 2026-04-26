"""
Cell Text Extractor - Extracts text from table cells using PaddleOCR
Provides high-quality OCR results per cell for accurate table data extraction
"""
import cv2
import numpy as np
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

from .ocr_engine import MultiLanguageOCREngine
from .config import OCRConfig


@dataclass
class CellText:
    """Text extracted from a table cell"""
    row: int
    col: int
    text: str
    confidence: float
    language: str
    is_header: bool = False
    raw_bbox: List = None
    
    def to_dict(self) -> Dict:
        return {
            'row': self.row,
            'col': self.col,
            'text': self.text,
            'confidence': confidence,
            'language': self.language,
            'is_header': self.is_header
        }


class CellTextExtractor:
    """Extract text from table cells using OCR"""
    
    def __init__(self, ocr_engine: MultiLanguageOCREngine = None, config: OCRConfig = None):
        """
        Initialize cell text extractor
        
        Args:
            ocr_engine: Existing OCR engine (creates new if None)
            config: OCR configuration
        """
        from .config import CPU_CONFIG
        
        self.config = config or CPU_CONFIG
        
        if ocr_engine is None:
            logger.info("Creating new OCR engine for cell extraction")
            self.ocr_engine = MultiLanguageOCREngine(self.config)
        else:
            self.ocr_engine = ocr_engine
        
        logger.info("Cell Text Extractor initialized")
    
    def extract_cells(self, image: np.ndarray, cells: List, 
                     min_confidence: float = 0.3) -> List[CellText]:
        """
        Extract text from cells in image
        
        For structure detection models (Table Transformer) that only provide
        table boundaries, we detect cell structure from OCR layout.
        
        Args:
            image: Source image (BGR)
            cells: List of CellBBox objects (may be empty for table regions)
            min_confidence: Filter results below this confidence
            
        Returns:
            List of CellText objects
        """
        if image is None or image.size == 0:
            logger.warning("Empty image provided")
            return []
        
        cell_texts = []
        
        # If cells list is empty, extract full region as a single text block
        # This is for models like Table Transformer that only detect boundaries
        if not cells:
            try:
                text, confidence, language = self._extract_cell_text(image)
                
                if confidence >= min_confidence:
                    cell_text = CellText(
                        row=0,
                        col=0,
                        text=text,
                        confidence=confidence,
                        language=language,
                        is_header=False,
                        raw_bbox=[0, 0, image.shape[1], image.shape[0]]
                    )
                    cell_texts.append(cell_text)
                    logger.info(f"Extracted table text: {len(text)} chars, confidence={confidence:.3f}")
            except Exception as e:
                logger.warning(f"Failed to extract text from table region: {e}")
            return cell_texts
        
        # If cells are provided, process each individually
        for cell in cells:
            cell_image = self._crop_cell(image, cell, padding=2)
            
            if cell_image is None or cell_image.size == 0:
                logger.debug(f"Empty cell image for row {cell.row}, col {cell.col}")
                continue
            
            try:
                text, confidence, language = self._extract_cell_text(cell_image)
                
                if confidence < min_confidence:
                    logger.debug(f"Low confidence {confidence:.2f} for cell ({cell.row}, {cell.col})")
                    continue
                
                cell_text = CellText(
                    row=cell.row,
                    col=cell.col,
                    text=text,
                    confidence=confidence,
                    language=language,
                    is_header=cell.is_header,
                    raw_bbox=[cell.x_min, cell.y_min, cell.x_max, cell.y_max]
                )
                
                cell_texts.append(cell_text)
                
            except Exception as e:
                logger.warning(f"Failed to extract text from cell ({cell.row}, {cell.col}): {e}")
                continue
        
        logger.info(f"Extracted text from {len(cell_texts)}/{len(cells)} cells")
        return cell_texts
    
    def _crop_cell(self, image: np.ndarray, cell, padding: int = 2) -> Optional[np.ndarray]:
        """
        Crop cell region from image
        
        Args:
            image: Source image
            cell: CellBBox object
            padding: Padding in pixels
            
        Returns:
            Cropped cell image
        """
        try:
            x_min = max(0, cell.x_min - padding)
            y_min = max(0, cell.y_min - padding)
            x_max = min(image.shape[1], cell.x_max + padding)
            y_max = min(image.shape[0], cell.y_max + padding)
            
            cell_image = image[y_min:y_max, x_min:x_max]
            
            if cell_image.size == 0:
                return None
            
            return cell_image
            
        except Exception as e:
            logger.error(f"Cell cropping failed: {e}")
            return None
    
    def _extract_cell_text(self, cell_image: np.ndarray) -> tuple:
        """
        Extract text from cell image using OCR
        
        Args:
            cell_image: Cropped cell image
            
        Returns:
            (text, confidence, language_detected)
        """
        # Get minimum dimension
        min_dim = min(cell_image.shape[0], cell_image.shape[1])
        
        # If cell is very small, upscale
        if min_dim < 20:
            scale = 20 / min_dim
            new_h = int(cell_image.shape[0] * scale)
            new_w = int(cell_image.shape[1] * scale)
            cell_image = cv2.resize(cell_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Light preprocessing - keep cell clarity
        cell_image = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
        cell_image = cv2.cvtColor(cell_image, cv2.COLOR_GRAY2BGR)  # Convert back for OCR
        
        # Run OCR on cell
        ocr_results = self.ocr_engine.process_document(cell_image)
        
        # Extract text from Arabic and English results
        texts = []
        confidences = []
        
        for lang_results in [ocr_results['ar'], ocr_results['en']]:
            for result in lang_results:
                texts.append(result.text)
                confidences.append(result.confidence)
        
        # Combine results
        combined_text = ' '.join(texts).strip() if texts else ''
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        # Detect language (simple: check for Arabic characters)
        language = 'ar' if any('\u0600' <= c <= '\u06FF' for c in combined_text) else 'en'
        
        return combined_text, float(avg_confidence), language
    
    def get_table_data(self, cell_texts: List[CellText], num_rows: int, 
                      num_cols: int) -> Dict:
        """
        Organize extracted cell texts into table structure
        
        Args:
            cell_texts: List of CellText objects
            num_rows: Number of rows in table
            num_cols: Number of columns in table
            
        Returns:
            Dictionary with headers and rows
        """
        # Create matrix for table data
        table_data = [['' for _ in range(num_cols)] for _ in range(num_rows)]
        
        # Fill in cell texts
        for cell_text in cell_texts:
            if 0 <= cell_text.row < num_rows and 0 <= cell_text.col < num_cols:
                table_data[cell_text.row][cell_text.col] = cell_text.text
        
        # Separate headers from data
        headers = table_data[0] if num_rows > 0 else []
        rows = table_data[1:] if num_rows > 1 else []
        
        return {
            'headers': headers,
            'rows': rows,
            'shape': [num_rows, num_cols],
            'num_rows': num_rows,
            'num_cols': num_cols
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test
    from table_transformer_extractor import TableTransformerExtractor
    
    extractor = TableTransformerExtractor()
    cell_extractor = CellTextExtractor()
    
    test_image = cv2.imread("test_mix.jpg")
    if test_image is not None:
        tables = extractor.detect_tables(test_image)
        
        for table in tables:
            print(f"Table {table.table_id}:")
            cell_texts = cell_extractor.extract_cells(test_image, table.cells)
            print(f"  Extracted {len(cell_texts)} cells")
            
            table_data = cell_extractor.get_table_data(cell_texts, table.num_rows, table.num_cols)
            print(f"  Headers: {table_data['headers']}")
            print(f"  Rows: {len(table_data['rows'])}")
    else:
        print("No test image found")
