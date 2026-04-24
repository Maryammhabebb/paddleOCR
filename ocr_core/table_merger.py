"""
Table Merger - Combines table structure and extracted text into final format
Produces clean, normalized table output for downstream processing
"""
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import uuid

logger = logging.getLogger(__name__)


@dataclass
class TableOutput:
    """Final table output format"""
    table_id: str
    page_num: int
    structure: Dict  # num_rows, num_cols, etc.
    data: Dict  # headers, rows
    metadata: Dict
    
    def to_dict(self) -> Dict:
        return {
            'table_id': self.table_id,
            'page_num': self.page_num,
            'structure': self.structure,
            'data': self.data,
            'metadata': self.metadata
        }


class TableMerger:
    """Merge table structure and extracted text"""
    
    @staticmethod
    def merge(table_structure, cell_texts: List, page_num: int = 1) -> TableOutput:
        """
        Merge table structure with extracted cell texts
        
        Args:
            table_structure: TableStructure object from Table Transformer
            cell_texts: List of CellText objects from OCR
            page_num: Page number in document
            
        Returns:
            TableOutput with complete table data
        """
        logger.info(f"Merging table {table_structure.table_id} with {len(cell_texts)} cells")
        
        # Build table matrix
        num_rows = table_structure.num_rows
        num_cols = table_structure.num_cols
        table_data = [[''] * num_cols for _ in range(num_rows)]
        confidence_matrix = [[0.0] * num_cols for _ in range(num_rows)]
        
        # Fill matrix with extracted text
        for cell_text in cell_texts:
            if 0 <= cell_text.row < num_rows and 0 <= cell_text.col < num_cols:
                table_data[cell_text.row][cell_text.col] = cell_text.text
                confidence_matrix[cell_text.row][cell_text.col] = cell_text.confidence
        
        # Extract headers (first row)
        headers = table_data[0] if num_rows > 0 else []
        rows = table_data[1:] if num_rows > 1 else []
        
        # Calculate statistics
        avg_confidence = TableMerger._calculate_avg_confidence(confidence_matrix)
        extraction_rate = TableMerger._calculate_extraction_rate(table_data)
        
        # Build structure info
        structure = {
            'num_rows': num_rows,
            'num_cols': num_cols,
            'bbox': list(table_structure.bbox),
            'confidence': table_structure.confidence
        }
        
        # Build data
        data = {
            'headers': headers,
            'rows': rows,
            'shape': [num_rows, num_cols]
        }
        
        # Build metadata
        metadata = {
            'table_id': table_structure.table_id,
            'page_number': page_num,
            'extraction_rate': extraction_rate,
            'average_confidence': avg_confidence,
            'total_cells': num_rows * num_cols,
            'extracted_cells': len(cell_texts),
            'empty_cells': (num_rows * num_cols) - len(cell_texts)
        }
        
        output = TableOutput(
            table_id=table_structure.table_id,
            page_num=page_num,
            structure=structure,
            data=data,
            metadata=metadata
        )
        
        logger.info(f"✓ Merged table: {extraction_rate:.1%} cells extracted, "
                   f"avg confidence: {avg_confidence:.3f}")
        
        return output
    
    @staticmethod
    def _calculate_avg_confidence(confidence_matrix: List[List[float]]) -> float:
        """Calculate average confidence from matrix"""
        non_zero = [c for row in confidence_matrix for c in row if c > 0]
        return sum(non_zero) / len(non_zero) if non_zero else 0.0
    
    @staticmethod
    def _calculate_extraction_rate(table_data: List[List[str]]) -> float:
        """Calculate fraction of cells with extracted text"""
        total = len(table_data) * len(table_data[0]) if table_data else 0
        extracted = sum(1 for row in table_data for cell in row if cell.strip())
        return extracted / total if total > 0 else 0.0
    
    @staticmethod
    def merge_all_tables(table_structures: List, cell_texts_list: List[List], 
                        page_num: int = 1) -> List[TableOutput]:
        """
        Merge multiple tables from same page
        
        Args:
            table_structures: List of TableStructure objects
            cell_texts_list: List of cell_texts lists (one per table)
            page_num: Page number
            
        Returns:
            List of TableOutput objects
        """
        outputs = []
        
        for table_structure, cell_texts in zip(table_structures, cell_texts_list):
            output = TableMerger.merge(table_structure, cell_texts, page_num)
            outputs.append(output)
        
        logger.info(f"✓ Merged {len(outputs)} table(s) from page {page_num}")
        return outputs


class TableNormalizer:
    """Normalize table output for consistent format"""
    
    @staticmethod
    def normalize(table_output: TableOutput) -> Dict:
        """
        Normalize table output to standard schema
        
        Matches the DocLing format:
        {
            "table_id": "...",
            "element_type": "table",
            "table_data": {
                "headers": [...],
                "rows": [...],
                "shape": [rows, cols]
            },
            "page_number": ...,
            "metadata": {...}
        }
        
        Args:
            table_output: TableOutput object
            
        Returns:
            Normalized dictionary
        """
        return {
            'table_id': table_output.table_id,
            'element_type': 'table',
            'page_number': table_output.page_num,
            'table_data': {
                'headers': table_output.data['headers'],
                'rows': table_output.data['rows'],
                'shape': table_output.data['shape']
            },
            'structure': table_output.structure,
            'metadata': table_output.metadata
        }
    
    @staticmethod
    def normalize_all(table_outputs: List[TableOutput]) -> List[Dict]:
        """
        Normalize multiple table outputs
        
        Args:
            table_outputs: List of TableOutput objects
            
        Returns:
            List of normalized dictionaries
        """
        return [TableNormalizer.normalize(output) for output in table_outputs]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("✓ Table merger module ready")
