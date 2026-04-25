"""
Image preprocessing: deskew, contrast enhancement, denoise, stamp/signature masking.
Adaptive detection works on any document layout without templates.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class ImagePreprocessor:
    """
    Preprocessing pipeline for OCR documents.
    
    Features:
    - Deskew: correct page rotation
    - Contrast enhancement: CLAHE for better text visibility
    - Denoise: reduce noise while preserving text edges
    - Stamp/signature detection & masking: adaptive blob detection
    - Optional table region auto-crop
    """
    
    def __init__(
        self,
        enable_deskew: bool = True,
        enable_contrast: bool = True,
        enable_denoise: bool = True,
        enable_signature_mask: bool = True,
        enable_crop_to_table: bool = False,
        signature_mask_aggressiveness: float = 0.5,  # 0.0-1.0, higher = more aggressive
    ):
        self.enable_deskew = enable_deskew
        self.enable_contrast = enable_contrast
        self.enable_denoise = enable_denoise
        self.enable_signature_mask = enable_signature_mask
        self.enable_crop_to_table = enable_crop_to_table
        self.signature_mask_aggressiveness = signature_mask_aggressiveness
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline.
        
        Args:
            image: RGB or BGR numpy array
        
        Returns:
            Preprocessed image (same format as input)
        """
        if image is None or image.size == 0:
            return image
        
        # Ensure we're working with a copy
        result = image.copy()
        
        # Convert to grayscale for processing (if not already)
        if len(result.shape) == 3:
            gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        else:
            gray = result.copy()
        
        # Step 1: Deskew
        if self.enable_deskew:
            gray = self._deskew(gray)
            if len(image.shape) == 3:
                result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                result = gray
        
        # Step 2: Denoise
        if self.enable_denoise:
            if len(result.shape) == 3:
                result = cv2.fastNlMeansDenoisingColored(result, None, h=10, templateWindowSize=7, searchWindowSize=21)
            else:
                result = cv2.fastNlMeansDenoising(result, None, h=10, templateWindowSize=7, searchWindowSize=21)
        
        # Step 3: Contrast enhancement
        if self.enable_contrast:
            if len(result.shape) == 3:
                # Convert to LAB, enhance L channel, convert back
                lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
                l_channel = lab[:, :, 0]
                l_channel = self._clahe(l_channel)
                lab[:, :, 0] = l_channel
                result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                result = self._clahe(result)
        
        # Step 4: Detect and mask stamps/signatures
        if self.enable_signature_mask:
            result = self._mask_signatures(result)
        
        # Step 5: Optional crop to table region
        if self.enable_crop_to_table:
            result = self._crop_to_table_region(result)
        
        return result
    
    @staticmethod
    def _deskew(gray: np.ndarray) -> np.ndarray:
        """
        Correct page skew/rotation using Hough transform.
        """
        # Threshold
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Find lines
        lines = cv2.HoughLines(binary, 1, np.pi / 180, 100)
        
        if lines is not None and len(lines) > 0:
            # Calculate median angle
            angles = []
            for line in lines:
                rho, theta = line[0]
                # Convert to degrees
                angle = (theta * 180 / np.pi) - 90
                if -45 <= angle <= 45:  # Filter out extremes
                    angles.append(angle)
            
            if angles:
                angle = np.median(angles)
                
                # Rotate image
                h, w = gray.shape
                center = (w // 2, h // 2)
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                gray = cv2.warpAffine(gray, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        
        return gray
    
    @staticmethod
    def _clahe(gray: np.ndarray, clip_limit: float = 2.0, grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        Contrast Limited Adaptive Histogram Equalization.
        Improves contrast locally without over-amplifying noise.
        """
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(gray)
    
    def _detect_signatures(self, image: np.ndarray) -> np.ndarray:
        """
        Detect stamp/handwritten regions using adaptive dark blob detection + texture analysis.
        
        Returns a binary mask where 255 = signature/stamp, 0 = text/clean area.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        h, w = gray.shape
        
        # Step 1: Dark pixel detection
        # Signatures/stamps are typically darker (lower pixel values)
        _, dark_binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
        
        # Step 2: Find connected components (potential blobs)
        num_labels, labels = cv2.connectedComponents(dark_binary)
        
        # Step 3: Analyze each blob
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for label in range(1, num_labels):
            blob_mask = (labels == label).astype(np.uint8) * 255
            
            # Get blob properties
            contours, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            
            contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(contour)
            
            # Filter blobs by size: too small = noise, too large = content
            min_blob_area = (h * w) * 0.001  # 0.1% of image
            max_blob_area = (h * w) * 0.4    # 40% of image
            
            if min_blob_area <= area <= max_blob_area:
                # Check if blob has irregular shape (handwritten/stamp-like)
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-5)
                
                # Signatures/stamps are non-circular, irregular
                # Text is more regular, so low circularity indicates handwritten
                if circularity < 0.6:  # Irregular shape
                    # Texture analysis: check stroke variation
                    if self._is_handwritten_texture(blob_mask):
                        mask = cv2.bitwise_or(mask, blob_mask)
        
        return mask
    
    @staticmethod
    def _is_handwritten_texture(blob_mask: np.ndarray, threshold: float = 0.3) -> bool:
        """
        Detect if blob has handwritten/irregular texture.
        Handwritten strokes have variable thickness and angles.
        Printed text is regular and crisp.
        """
        # Dilate and erode to analyze stroke patterns
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(blob_mask, kernel, iterations=1)
        eroded = cv2.erode(blob_mask, kernel, iterations=1)
        
        # Difference indicates irregular strokes
        diff = cv2.absdiff(dilated, eroded)
        irregular_ratio = np.sum(diff > 0) / (np.sum(blob_mask > 0) + 1e-5)
        
        # High irregularity score = handwritten
        return irregular_ratio > threshold
    
    def _mask_signatures(self, image: np.ndarray) -> np.ndarray:
        """
        Detect signatures/stamps and replace with white background.
        """
        sig_mask = self._detect_signatures(image)
        
        if np.sum(sig_mask) == 0:
            # No signatures detected
            return image
        
        # Expand mask slightly to ensure full coverage
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        sig_mask = cv2.dilate(sig_mask, kernel, iterations=2)
        
        # Replace masked areas with white
        if len(image.shape) == 3:
            image[sig_mask > 0] = [255, 255, 255]
        else:
            image[sig_mask > 0] = 255
        
        return image
    
    @staticmethod
    def _find_table_bounds(image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Auto-detect table region (main content area).
        Returns (x1, y1, x2, y2) or None if not found.
        
        Heuristic: Tables have high text density, regular structure.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        h, w = gray.shape
        
        # Detect text-rich regions using Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Horizontal accumulation: find dense rows
        h_profile = np.sum(edges, axis=1)
        v_profile = np.sum(edges, axis=0)
        
        # Find start/end of content
        threshold = np.max(h_profile) * 0.1
        rows = np.where(h_profile > threshold)[0]
        cols = np.where(v_profile > threshold)[0]
        
        if len(rows) == 0 or len(cols) == 0:
            return None
        
        y1, y2 = rows[0], rows[-1]
        x1, x2 = cols[0], cols[-1]
        
        # Add margin
        margin = int(min(h, w) * 0.02)
        y1 = max(0, y1 - margin)
        y2 = min(h, y2 + margin)
        x1 = max(0, x1 - margin)
        x2 = min(w, x2 + margin)
        
        return (x1, y1, x2, y2)
    
    def _crop_to_table_region(self, image: np.ndarray) -> np.ndarray:
        """
        Crop to detected table region, removing margins and extra whitespace.
        """
        bounds = self._find_table_bounds(image)
        
        if bounds is None:
            return image
        
        x1, y1, x2, y2 = bounds
        return image[y1:y2, x1:x2]
