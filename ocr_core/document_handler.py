"""
Document Handler - Processes PDFs, images, and documents with table detection
Handles conversion of various formats and detects tabular data
"""
import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Union
import pypdf
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

class DocumentHandler:
    """Handles various document formats: PDF, JPG, PNG, etc."""
    
    SUPPORTED_FORMATS = {'.pdf', '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    TABLE_DETECTION_THRESHOLD = 0.5
    
    def __init__(self):
        """Initialize document handler"""
        logger.info("Document Handler initialized with PyMuPDF support")
    
    @staticmethod
    def is_supported(file_path: str) -> bool:
        """Check if file format is supported"""
        return Path(file_path).suffix.lower() in DocumentHandler.SUPPORTED_FORMATS
    
    def load_document(self, file_path: str) -> Union[List[np.ndarray], np.ndarray]:
        """
        Load a document and return as image(s)
        
        Args:
            file_path: Path to document (PDF or image)
            
        Returns:
            List of images for PDFs, single image for image files
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        suffix = file_path.suffix.lower()
        
        if suffix == '.pdf':
            return self.pdf_to_images(str(file_path))
        else:
            # Load image directly
            image = cv2.imread(str(file_path))
            if image is None:
                raise ValueError(f"Failed to load image: {file_path}")
            return image
    
    def pdf_to_images(self, pdf_path: str, dpi: int = 100) -> List[np.ndarray]:
        """
        Convert PDF pages to images using PyMuPDF (optimized for speed)
        
        Args:
            pdf_path: Path to PDF file
            dpi: Resolution for conversion (default 150 for faster processing)
            
        Returns:
            List of numpy arrays (images)
        """
        try:
            logger.info(f"Converting PDF to images: {pdf_path}")
            pdf_document = fitz.open(pdf_path)
            total_pages = len(pdf_document)
            logger.info(f"  Total pages: {total_pages}")
            
            # Set zoom level based on DPI (default 72 DPI = zoom 1.0)
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            
            images_cv = []
            for page_num in range(total_pages):
                page = pdf_document[page_num]
                
                # Show progress for long PDFs
                if page_num % max(1, total_pages // 5) == 0:
                    logger.info(f"  Converting page {page_num + 1}/{total_pages}...")
                
                # Render page to pixmap
                pix = page.get_pixmap(matrix=mat, alpha=False)
                
                # Direct conversion: pixmap samples to numpy array
                # This is much faster than PIL conversion
                img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                
                # Convert RGB to BGR for OpenCV
                img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                images_cv.append(img_cv)
            
            pdf_document.close()
            logger.info(f"✓ Converted {len(images_cv)} pages from PDF")
            return images_cv
            
        except Exception as e:
            logger.error(f"PDF conversion failed: {e}")
            raise
    
    def extract_text_from_pdf(self, pdf_path: str) -> Dict[int, str]:
        """
        Extract embedded text from PDF using PyPDF2 (very fast)
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dict mapping page number to extracted text
        """
        try:
            extracted_text = {}
            with open(pdf_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    extracted_text[page_num] = text if text else ""
            
            # Check if extraction was meaningful
            total_chars = sum(len(t) for t in extracted_text.values())
            if total_chars > 0:
                logger.info(f"✓ Fast text extraction successful: {total_chars} characters")
                return extracted_text
            else:
                logger.info("⚠ No text found in PDF (likely image-based)")
                return {}
                
        except Exception as e:
            logger.warning(f"Text extraction failed: {e}")
            return {}
    


    
    def process_multiple_pages(self, file_path: str) -> List[Dict]:
        """
        Process multi-page document (PDF)
        
        Args:
            file_path: Path to PDF or multi-page document
            
        Returns:
            List of page data with detected tables
        """
        logger.info(f"Processing multi-page document: {file_path}")
        
        # Load document
        images = self.load_document(file_path)
        
        # Handle single image
        if isinstance(images, np.ndarray):
            images = [images]
        
        pages = []
        for page_num, image in enumerate(images, 1):
            # Detect tables on this page
            tables = self.detect_tables(image)
            
            pages.append({
                'page_number': page_num,
                'image': image,
                'height': image.shape[0],
                'width': image.shape[1],
                'tables': tables,
                'table_count': len(tables)
            })
            
            logger.info(f"  Page {page_num}: {len(tables)} tables detected")
        
        return pages


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract raw text directly from PDF (without OCR)
    Useful for text-based PDFs
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        Extracted text
    """
    try:
        text = ""
        with open(pdf_path, 'rb') as file:
            reader = pypdf.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text()
        return text
    except Exception as e:
        logger.warning(f"Failed to extract text from PDF: {e}")
        return ""

    def process_multiple_pages(self, file_path: str) -> List[Dict]:
        """
        Process a multi-page document (PDF or image)
        
        Returns:
            List of pages with metadata
        """
        logger.info(f"Processing multi-page document: {file_path}")
        
        # Load document
        images = self.load_document(file_path)
        
        # Handle single image
        if isinstance(images, np.ndarray):
            images = [images]
        
        pages = []
        for page_num, image in enumerate(images, 1):
            pages.append({
                'page_number': page_num,
                'image': image,
                'height': image.shape[0],
                'width': image.shape[1]
            })
            
            logger.info(f"  Page {page_num}: Loaded ({image.shape[1]}x{image.shape[0]})")