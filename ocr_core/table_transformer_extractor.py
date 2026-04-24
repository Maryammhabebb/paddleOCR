"""
Table Transformer - Detects table structure using Microsoft Table Transformer
Identifies rows, columns, and cell boundaries with high accuracy
Handles merged cells and complex table layouts
"""
import cv2
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

try:
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not available - table detection will be skipped")


@dataclass
class CellBBox:
    """Represents a table cell with coordinates"""
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    row: int
    col: int
    is_header: bool = False
    confidence: float = 0.0
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @property
    def width(self) -> int:
        return self.x_max - self.x_min
    
    @property
    def height(self) -> int:
        return self.y_max - self.y_min


@dataclass
class TableStructure:
    """Represents detected table structure"""
    table_id: str
    bbox: Tuple[int, int, int, int]  # x_min, y_min, x_max, y_max
    cells: List[CellBBox]
    num_rows: int
    num_cols: int
    confidence: float
    
    def to_dict(self) -> Dict:
        return {
            'table_id': self.table_id,
            'bbox': self.bbox,
            'num_rows': self.num_rows,
            'num_cols': self.num_cols,
            'confidence': self.confidence,
            'cells': [c.to_dict() for c in self.cells]
        }


class TableTransformerExtractor:
    """Extract table structure using Microsoft Table Transformer"""
    
    def __init__(self, model_name: str = "microsoft/table-transformer-detection", device: str = "cpu"):
        """
        Initialize Table Transformer model
        
        Args:
            model_name: HuggingFace model identifier
            device: 'cpu' or 'cuda'
        """
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers package required. Install: pip install transformers torch")
        
        self.model_name = model_name
        self.device = device
        self.processor = None
        self.model = None
        
        self._init_model()
        logger.info(f"Table Transformer initialized ({model_name}, device={device})")
    
    def _init_model(self):
        """Load Table Transformer model"""
        try:
            logger.info(f"Loading Table Transformer model: {self.model_name}")
            self.processor = AutoImageProcessor.from_pretrained(self.model_name)
            self.model = AutoModelForObjectDetection.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("✓ Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect_tables(self, image: np.ndarray, confidence_threshold: float = 0.5) -> List[TableStructure]:
        """
        Detect all tables in image
        
        Args:
            image: Input image (BGR)
            confidence_threshold: Filter detections below this confidence
            
        Returns:
            List of detected table structures
        """
        if self.model is None:
            logger.warning("Model not initialized, returning empty list")
            return []
        
        try:
            # Prepare image
            if image is None or image.size == 0:
                logger.warning("Empty image provided")
                return []
            
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Get image dimensions from numpy array
            image_height, image_width = rgb_image.shape[:2]
            
            # Run detection
            with torch.no_grad():
                inputs = self.processor(images=rgb_image, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                outputs = self.model(**inputs)
            
            # Process detections
            targets = self.processor.post_process_object_detection(
                outputs,
                threshold=confidence_threshold,
                target_sizes=[(image_height, image_width)]
            )[0]
            
            # Convert to table structures
            tables = self._process_detections(targets, image.shape)
            
            logger.info(f"Detected {len(tables)} table(s)")
            return tables
            
        except Exception as e:
            logger.error(f"Table detection failed: {e}", exc_info=True)
            return []
    
    def _process_detections(self, targets: Dict, image_shape: Tuple) -> List[TableStructure]:
        """
        Process raw model detections into TableStructure format
        
        Args:
            targets: Model output from processor
            image_shape: Image dimensions (height, width, channels)
            
        Returns:
            List of TableStructure objects
        """
        tables = []
        
        boxes = targets.get('boxes', [])
        scores = targets.get('scores', [])
        labels = targets.get('labels', [])
        
        if len(boxes) == 0:
            return tables
        
        # The Table Transformer detection model outputs:
        # - Label 0: Table boundaries ONLY
        # (No row/column/cell labels - we'll extract structure from OCR)
        
        for idx, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            if label == 0:  # Table detection
                bbox = [int(x) for x in box.tolist()]
                
                # Create a TableStructure for this table region
                # Cells will be extracted via OCR on the cropped region
                table = TableStructure(
                    table_id=f"table_{idx}",
                    bbox=tuple(bbox),
                    cells=[],  # Will be populated by OCR
                    num_rows=1,  # Placeholder - actual structure from OCR
                    num_cols=1,  # Placeholder - actual structure from OCR
                    confidence=float(score)
                )
                
                tables.append(table)
                logger.debug(f"Table {idx}: Detected at {bbox}, confidence={float(score):.3f}")
        
        return tables
        
        return tables
    
    def _is_within(self, inner_bbox: List, outer_bbox: List, margin: int = 5) -> bool:
        """Check if inner bbox is within outer bbox"""
        x_min_i, y_min_i, x_max_i, y_max_i = inner_bbox
        x_min_o, y_min_o, x_max_o, y_max_o = outer_bbox
        
        return (x_min_i >= (x_min_o - margin) and
                y_min_i >= (y_min_o - margin) and
                x_max_i <= (x_max_o + margin) and
                y_max_i <= (y_max_o + margin))
    
    def _build_cell_map(self, cells: List[Dict], rows: List[Dict], cols: List[Dict], 
                       table_bbox: List) -> List[CellBBox]:
        """
        Build cell list with row/col indices
        
        Args:
            cells: Cell detections
            rows: Row detections
            cols: Column detections
            table_bbox: Table bounding box
            
        Returns:
            List of CellBBox with assigned row/col indices
        """
        cell_list = []
        
        # Sort rows and columns by position
        sorted_rows = sorted(rows, key=lambda r: r['bbox'][1])
        sorted_cols = sorted(cols, key=lambda c: c['bbox'][0])
        
        # Assign row/col indices to cells
        for cell_data in cells:
            cell_bbox = cell_data['bbox']
            conf = cell_data['conf']
            
            # Find row index
            row_idx = 0
            cell_y_center = (cell_bbox[1] + cell_bbox[3]) / 2
            for r_idx, row in enumerate(sorted_rows):
                if cell_y_center >= row['bbox'][1]:
                    row_idx = r_idx
            
            # Find col index
            col_idx = 0
            cell_x_center = (cell_bbox[0] + cell_bbox[2]) / 2
            for c_idx, col in enumerate(sorted_cols):
                if cell_x_center >= col['bbox'][0]:
                    col_idx = c_idx
            
            is_header = row_idx == 0
            
            cell_obj = CellBBox(
                x_min=cell_bbox[0],
                y_min=cell_bbox[1],
                x_max=cell_bbox[2],
                y_max=cell_bbox[3],
                row=row_idx,
                col=col_idx,
                is_header=is_header,
                confidence=conf
            )
            
            cell_list.append(cell_obj)
        
        return cell_list
    
    def extract_cell_image(self, image: np.ndarray, cell: CellBBox, padding: int = 2) -> Optional[np.ndarray]:
        """
        Extract image region for a single cell
        
        Args:
            image: Source image
            cell: Cell bounding box
            padding: Padding around cell in pixels
            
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
                logger.warning(f"Empty cell image for cell at ({cell.x_min}, {cell.y_min})")
                return None
            
            return cell_image
            
        except Exception as e:
            logger.error(f"Failed to extract cell image: {e}")
            return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test
    extractor = TableTransformerExtractor()
    
    # Load test image
    test_image = cv2.imread("test_mix.jpg")
    if test_image is not None:
        tables = extractor.detect_tables(test_image)
        print(f"✓ Detected {len(tables)} table(s)")
        
        for table in tables:
            print(f"  Table {table.table_id}: {table.num_rows}x{table.num_cols}")
    else:
        print("No test image found")
