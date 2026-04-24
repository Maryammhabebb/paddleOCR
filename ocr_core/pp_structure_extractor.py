"""PP-Structure V3 based table extraction - PaddleOCR's native latest approach"""

import logging
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import cv2
import re
import html

logger = logging.getLogger(__name__)

try:
    from paddleocr import PPStructureV3
    HAS_PPSTRUCTURE = True
except ImportError:
    HAS_PPSTRUCTURE = False
    logger.warning("PPStructureV3 not available - table structure detection will be skipped")


@dataclass
class Cell:
    """Represents a table cell with content and position"""
    row: int
    col: int
    text: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # [x_min, y_min, x_max, y_max]


@dataclass
class TableData:
    """Structured table data with rows and columns"""
    table_id: str
    rows: List[List[str]]  # List of rows, each containing cells
    headers: List[str]  # First row as headers
    num_rows: int
    num_cols: int
    cells: List[Cell]  # Individual cells with metadata
    bbox: Tuple[int, int, int, int]  # Table bounding box
    confidence: float = 1.0


class PPStructureExtractor:
    """Extract table structure using PaddleOCR's PP-StructureV3 model"""
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize PP-Structure V3 extractor
        
        Args:
            use_gpu: Whether to use GPU (not directly supported, model auto-selects)
        """
        if not HAS_PPSTRUCTURE:
            logger.warning("PPStructureV3 not available - tables will not be processed")
            self.model = None
            self.use_gpu = False
            return
        
        try:
            # PPStructureV3 auto-selects device, no use_gpu parameter
            self.model = PPStructureV3()
            logger.info(f"✓ PPStructureV3 initialized successfully")
        except Exception as e:
            logger.warning(f"PPStructureV3 initialization failed: {e}, continuing without table detection")
            self.model = None
    
    def detect_and_extract_tables(self, image: np.ndarray) -> List[TableData]:
        """
        Detect and extract tables from image using PP-Structure
        
        Args:
            image: Input image (BGR)
            
        Returns:
            List of TableData objects with full structure
        """
        if self.model is None:
            logger.warning("PPStructure model not available")
            return []
        
        if image is None or image.size == 0:
            logger.warning("Empty image provided")
            return []
        
        try:
            logger.info("  → Detecting table structures with PP-Structure...")
            
            # Run PP-Structure inference (PPStructureV3 exposes predict, not __call__).
            result = self.model.predict(image)
            
            if result is None or len(result) == 0:
                logger.info("  → No tables detected")
                return []
            
            tables = []

            # Result is a page list; each page contains `table_res_list` entries.
            table_idx = 0
            for page_result in result:
                table_res_list = page_result.get('table_res_list', []) if hasattr(page_result, 'get') else []

                for table_result in table_res_list:
                    try:
                        table_data = self._parse_table_result(table_result, table_idx, image)
                        if table_data:
                            tables.append(table_data)
                            table_idx += 1
                    except Exception as e:
                        logger.warning(f"Failed to parse table {table_idx}: {e}")
                        table_idx += 1
                        continue
            
            logger.info(f"  ✓ Detected {len(tables)} table(s)")
            return tables
            
        except Exception as e:
            logger.error(f"Table detection failed: {e}", exc_info=True)
            return []
    
    def _parse_table_result(self, result, table_idx: int, image: np.ndarray) -> Optional[TableData]:
        """
        Parse PPStructureV3 result into TableData format
        
        Args:
            result: Raw PPStructureV3 output (dict with type, bbox, res)
            table_idx: Table index
            image: Original image for bbox extraction
            
        Returns:
            Parsed TableData object
        """
        try:
            # SingleTableRecognitionResult behaves like dict.
            # Relevant keys: `pred_html`, `cell_box_list`, `table_ocr_pred`.
            pred_html = result.get('pred_html', '') if hasattr(result, 'get') else ''
            cell_box_list = result.get('cell_box_list', []) if hasattr(result, 'get') else []

            # Fallback to full image bbox if table bbox is unavailable in this API shape.
            bbox = [0, 0, image.shape[1], image.shape[0]]

            rows = self._parse_html_rows(pred_html)
            if not rows:
                logger.warning(f"Empty table HTML for table {table_idx}")
                return None

            cells, headers = self._build_cells_from_rows(rows, cell_box_list, bbox)
            
            num_rows = len(rows)
            num_cols = max(len(row) for row in rows) if rows else 0
            
            table_data = TableData(
                table_id=f"table_{table_idx}",
                rows=rows,
                headers=headers if headers else (rows[0] if rows else []),
                num_rows=num_rows,
                num_cols=num_cols,
                cells=cells,
                bbox=tuple(bbox),
                confidence=0.95  # PPStructureV3 is highly reliable
            )
            
            logger.debug(f"Table {table_idx}: {num_rows}×{num_cols} grid, {len(cells)} cells extracted")
            return table_data
            
        except Exception as e:
            logger.warning(f"Failed to parse table result: {e}")
            return None

    def _parse_html_rows(self, pred_html: str) -> List[List[str]]:
        """Parse table rows/cells from PPStructure `pred_html`."""
        if not pred_html:
            return []

        rows: List[List[str]] = []
        tr_blocks = re.findall(r'<tr[^>]*>(.*?)</tr>', pred_html, flags=re.IGNORECASE | re.DOTALL)

        for tr in tr_blocks:
            cell_blocks = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', tr, flags=re.IGNORECASE | re.DOTALL)
            row: List[str] = []
            for raw_cell in cell_blocks:
                # Strip nested tags and decode HTML entities.
                text = re.sub(r'<[^>]+>', ' ', raw_cell)
                text = html.unescape(text)
                text = re.sub(r'\s+', ' ', text).strip()
                row.append(text)
            if row:
                rows.append(row)

        # Normalize to rectangular grid for predictable output shape.
        if rows:
            max_cols = max(len(r) for r in rows)
            rows = [r + [''] * (max_cols - len(r)) for r in rows]

        return rows

    def _build_cells_from_rows(self, rows: List[List[str]], cell_box_list: List, table_bbox: List) -> Tuple[List[Cell], List[str]]:
        """Build Cell objects by mapping parsed rows to PPStructure cell boxes."""
        cells: List[Cell] = []
        flat_index = 0

        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                if flat_index < len(cell_box_list):
                    box = cell_box_list[flat_index]
                    try:
                        arr = np.asarray(box).flatten().tolist()
                    except Exception:
                        arr = []
                    if len(arr) >= 4:
                        bbox = (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))
                    else:
                        bbox = tuple(table_bbox)
                else:
                    bbox = tuple(table_bbox)

                cells.append(Cell(row=r, col=c, text=text, confidence=0.9, bbox=bbox))
                flat_index += 1

        headers = rows[0] if rows else []
        return cells, headers
    
    def _parse_ppstructure_cells(self, cell_list: List[Dict], table_bbox: List) -> Tuple[List[List[str]], List[Cell], List[str]]:
        """
        Parse PPStructureV3 cell list into rows, cells, and headers
        
        Args:
            cell_list: List of cells from PPStructureV3
            table_bbox: Bounding box of table region
            
        Returns:
            Tuple of (rows, cells, headers)
        """
        rows = []
        cells = []
        headers = []
        
        try:
            # cell_list contains dicts like:
            # {'text': 'header1', 'bbox': [...], 'row': 0, 'col': 0, 'confidence': 0.95}
            
            if not cell_list:
                return [], [], []
            
            # Group cells by row
            max_row = max((c.get('row', 0) for c in cell_list), default=0)
            max_col = max((c.get('col', 0) for c in cell_list), default=0)
            
            # Create empty rows grid
            rows = [['' for _ in range(max_col + 1)] for _ in range(max_row + 1)]
            
            # Fill in cells
            for cell_dict in cell_list:
                row_idx = int(cell_dict.get('row', 0))
                col_idx = int(cell_dict.get('col', 0))
                cell_text = str(cell_dict.get('text', ''))
                cell_bbox = cell_dict.get('bbox', table_bbox)
                confidence = float(cell_dict.get('confidence', 0.9))
                
                # Ensure row/col are within bounds
                if row_idx < len(rows) and col_idx < len(rows[row_idx]):
                    rows[row_idx][col_idx] = cell_text
                
                # Create Cell object
                if isinstance(cell_bbox, (list, tuple)) and len(cell_bbox) >= 4:
                    bbox = tuple(cell_bbox[:4])
                else:
                    bbox = table_bbox
                
                cell = Cell(
                    row=row_idx,
                    col=col_idx,
                    text=cell_text,
                    confidence=confidence,
                    bbox=bbox
                )
                cells.append(cell)
            
            # Extract headers (first row)
            headers = rows[0] if rows else []
            
            return rows, cells, headers
            
        except Exception as e:
            logger.warning(f"Failed to parse PPStructure cells: {e}")
            return [], [], []
    
    def _parse_html_table(self, html_content: List, table_bbox: List) -> Tuple[List[List[str]], List[Cell], List[str]]:
        """
        Fallback HTML table parser (for compatibility)
        
        Args:
            html_content: HTML or list content
            table_bbox: Bounding box of table region
            
        Returns:
            Tuple of (rows, cells, headers)
        """
        # For PPStructureV3, this shouldn't be called, but keeping for safety
        return self._parse_ppstructure_cells(html_content if isinstance(html_content, list) else [], table_bbox)
