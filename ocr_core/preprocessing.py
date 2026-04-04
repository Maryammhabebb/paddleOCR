"""Document preprocessing module for OCR pipeline"""
import cv2
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class DocumentPreprocessor:
    """Handles all preprocessing steps for scanned documents"""
    
    @staticmethod
    def load_image(image_path: str, target_dpi: int = 300) -> np.ndarray:
        """Load and normalize image"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        logger.info(f"Loaded image: {image.shape}")
        return image
    
    @staticmethod
    def denoise(image: np.ndarray) -> np.ndarray:
        """Remove noise while preserving edges - GENTLE denoising"""
        # Use light bilateral filter to avoid blurring
        denoised = cv2.bilateralFilter(image, 5, 50, 50)
        logger.debug("Applied gentle bilateral denoising")
        return denoised
    
    @staticmethod
    def detect_skew(image: np.ndarray) -> float:
        """Detect document skew angle"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use Canny edge detection
        edges = cv2.Canny(gray, 100, 200)
        
        # Detect lines using HoughLines
        lines = cv2.HoughLines(edges, 1, np.pi/180, 100)
        
        if lines is None:
            return 0.0
        
        angles = []
        for line in lines:
            rho, theta = line[0]
            angle = np.degrees(theta) - 90
            angles.append(angle)
        
        # Use median angle for robustness
        median_angle = np.median(angles) if angles else 0
        logger.debug(f"Detected skew angle: {median_angle:.2f}°")
        return median_angle
    
    @staticmethod
    def deskew(image: np.ndarray, angle: Optional[float] = None) -> np.ndarray:
        """Correct document skew"""
        if angle is None:
            angle = DocumentPreprocessor.detect_skew(image)
        
        if abs(angle) < 0.5:  # No significant skew
            return image
        
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Calculate new bounding dimensions
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]
        
        # Apply rotation
        deskewed = cv2.warpAffine(image, rotation_matrix, (new_w, new_h), 
                                   borderMode=cv2.BORDER_REPLICATE)
        logger.debug(f"Deskewed by {angle:.2f}°")
        return deskewed
    
    @staticmethod
    def enhance_contrast(image: np.ndarray) -> np.ndarray:
        """Enhance contrast LIGHTLY for OCR - preserve original quality"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE very gently (low clipLimit to avoid over-processing)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        logger.debug("Applied light CLAHE enhancement (preserving quality)")
        return enhanced
    
    @staticmethod
    def binarize(image: np.ndarray) -> np.ndarray:
        """Convert to binary for better text detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use Otsu's thresholding for automatic threshold selection
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        logger.debug("Applied binary thresholding")
        return binary
    
    @staticmethod
    def detect_watermark_regions(image: np.ndarray) -> list:
        """Detect potential watermark regions (faint text/patterns)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect areas with very low contrast (potential watermarks)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
        morphed = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        
        # Find contours of low-contrast regions
        contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        watermark_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:  # Filter small regions
                x, y, w, h = cv2.boundingRect(contour)
                watermark_regions.append((x, y, w, h))
        
        logger.debug(f"Detected {len(watermark_regions)} potential watermark regions")
        return watermark_regions
    
    @staticmethod
    def process_document_array(image: np.ndarray, config: 'OCRConfig' = None) -> np.ndarray:
        """Preprocess a numpy array (image already loaded)"""
        from .config import CPU_CONFIG
        if config is None:
            config = CPU_CONFIG
        
        # Preprocessing pipeline
        if config.enable_denoising:
            image = DocumentPreprocessor.denoise(image)
        
        if config.enable_deskew:
            image = DocumentPreprocessor.deskew(image)
        
        if config.enable_contrast_enhancement:
            image = DocumentPreprocessor.enhance_contrast(image)
        
        logger.info(f"Preprocessing complete: {image.shape}")
        return image
    
    @staticmethod
    def process_document(image_path: str, config: 'OCRConfig' = None) -> np.ndarray:
        """Run complete preprocessing pipeline"""
        from .config import CPU_CONFIG
        if config is None:
            config = CPU_CONFIG
        
        # Load image
        image = DocumentPreprocessor.load_image(image_path)
        return DocumentPreprocessor.process_document_array(image, config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    # Test preprocessing
    test_image = "test_mix.jpg"
    try:
        processed = DocumentPreprocessor.process_document(test_image)
        cv2.imwrite("processed_output.jpg", processed)
        print("✓ Preprocessing successful")
    except Exception as e:
        print(f"Error: {e}")
