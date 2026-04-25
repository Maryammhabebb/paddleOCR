"""
Text processing: normalization, deduplication, and noise cleaning.
Handles Arabic/English bilingual text with numeral normalization and dedup.
"""

import re
from typing import Any, Dict, List

from .helpers import bbox_center, bbox_contains_point, to_xyxy_bbox


# Arabic numerals to English numerals mapping
ARABIC_TO_ENGLISH_NUMERALS = {
    '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
    '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
}

# Extended numerals (sometimes used in some contexts)
EXTENDED_ARABIC_NUMERALS = {
    '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4',
    '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
}

# Combine all numeral mappings
ALL_NUMERAL_MAPS = {**ARABIC_TO_ENGLISH_NUMERALS, **EXTENDED_ARABIC_NUMERALS}


def normalize_numerals(text: str) -> str:
    """
    Convert all Arabic/extended numerals to English numerals.
    Preserves all punctuation and non-numeric characters.
    
    Example: "١٢-٩" -> "12-9", "من ١:٣٠ الي ٢:١٥" -> "من 1:30 الي 2:15"
    """
    result = []
    for char in text:
        if char in ALL_NUMERAL_MAPS:
            result.append(ALL_NUMERAL_MAPS[char])
        else:
            result.append(char)
    return ''.join(result)


def is_likely_noise(text: str) -> bool:
    """
    Detect if text is likely OCR noise/junk.
    Returns True if should be filtered.
    """
    if not text or not text.strip():
        return True
    
    # Very short random chars or only underscores/dashes
    if len(text.strip()) <= 2 and all(c in '_-_' for c in text.strip()):
        return True
    
    # Mostly garbage chars with no real content
    garbage_chars = '_-–—|[](){}«»'
    if len(text.strip()) >= 3:
        garbage_ratio = sum(1 for c in text.strip() if c in garbage_chars) / len(text.strip())
        if garbage_ratio > 0.7:
            return True
    
    return False


def boxes_overlap(bbox1: List | None, bbox2: List | None, threshold: float = 0.6) -> bool:
    """
    Check if two bboxes overlap significantly.
    Returns True if intersection area >= threshold * min(bbox1_area, bbox2_area).
    
    Bboxes expected as [x1, y1, x2, y2].
    """
    if not bbox1 or not bbox2:
        return False
    
    try:
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
    except (ValueError, TypeError):
        return False
    
    # Compute intersection
    ix1 = max(x1_1, x1_2)
    iy1 = max(y1_1, y1_2)
    ix2 = min(x2_1, x2_2)
    iy2 = min(y2_1, y2_2)
    
    if ix2 <= ix1 or iy2 <= iy1:
        return False  # No overlap
    
    intersection = (ix2 - ix1) * (iy2 - iy1)
    bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    min_area = min(bbox1_area, bbox2_area)
    
    if min_area == 0:
        return False
    
    return intersection / min_area >= threshold


def deduplicate_lines(
    lines: List[Dict[str, Any]],
    overlap_threshold: float = 0.6,
    lang_priority: List[str] | None = None,
) -> List[Dict[str, Any]]:
    """
    Remove duplicate/overlapping OCR lines.
    
    Strategy:
    1. Preserve the original OCR/layout order as much as possible.
    2. For overlapping lines, choose winner by language priority, then confidence.
    3. Remove lines detected as noise.
    
    Args:
        lines: List of line dicts with keys: index, lang, text, confidence, bbox
        overlap_threshold: Spatial overlap ratio to consider duplicates
        lang_priority: Language order to prefer (e.g., ["ar", "en"])
    
    Returns:
        Deduplicated list of lines.
    """
    if not lines:
        return []
    
    if lang_priority is None:
        lang_priority = ["ar", "en"]
    
    # Build priority map
    lang_to_priority = {lang: i for i, lang in enumerate(lang_priority)}
    
    # Filter out obvious noise first
    filtered = [line for line in lines if not is_likely_noise(line.get("text", ""))]
    
    def is_better_candidate(candidate: Dict[str, Any], current: Dict[str, Any]) -> bool:
        """Prefer language priority first, then confidence as tie-breaker."""
        c_lang = lang_to_priority.get(candidate.get("lang", ""), 999)
        cur_lang = lang_to_priority.get(current.get("lang", ""), 999)
        if c_lang != cur_lang:
            return c_lang < cur_lang
        return candidate.get("confidence", 0) > current.get("confidence", 0)

    # Iterate in original order to preserve document structure
    kept = []
    for line in filtered:
        line_bbox = to_xyxy_bbox(line.get("bbox"))
        
        # If overlapping with a kept line, keep the better one but keep position
        duplicate_idx = None
        for idx, kept_line in enumerate(kept):
            kept_bbox = to_xyxy_bbox(kept_line.get("bbox"))
            if boxes_overlap(line_bbox, kept_bbox, threshold=overlap_threshold):
                duplicate_idx = idx
                break
        
        if duplicate_idx is None:
            kept.append(line)
        elif is_better_candidate(line, kept[duplicate_idx]):
            kept[duplicate_idx] = line
    
    return kept


def sort_lines_by_layout(lines: List[Dict[str, Any]], y_tolerance: float = 12.0) -> List[Dict[str, Any]]:
    """
    Sort lines by image structure: top-to-bottom, then left-to-right within each row.
    Falls back to existing index when bbox is missing.
    """
    def sort_key(line: Dict[str, Any]):
        bbox = to_xyxy_bbox(line.get("bbox"))
        if not bbox:
            idx = line.get("index", 999999)
            return (999999.0, 999999.0, idx)

        x1, y1, x2, y2 = bbox
        y_bucket = round(float(y1) / y_tolerance) if y_tolerance > 0 else float(y1)
        return (y_bucket, float(x1), line.get("index", 999999))

    return sorted(lines, key=sort_key)


def normalize_time_format(text: str) -> str:
    """
    Normalize time-like patterns: "١-٩", "1_11", "٦-٧" etc.
    Convert to canonical format "X-Y" where X, Y are arabic or english numerals.
    
    This handles OCR noise where separators get corrupted.
    """
    # First normalize numerals
    text = normalize_numerals(text)
    
    # Match patterns like "1-9", "11_9", "3 6", etc. and normalize to "X-Y"
    # Pattern: digit(s) + separator(s) + digit(s)
    time_pattern = r'(\d+)\s*[-_\s–—]\s*(\d+)'
    
    def replace_time(match):
        start, end = match.groups()
        return f"{start}-{end}"
    
    text = re.sub(time_pattern, replace_time, text)
    
    return text


def clean_ocr_text(text: str, preserve_punctuation: bool = True) -> str:
    """
    General OCR text cleanup while preserving semantics and punctuation.
    
    Handles:
    - Extra whitespace
    - Mixed numerals (normalize to English)
    - Common OCR corruptions
    """
    if not text:
        return text
    
    # Normalize numerals
    text = normalize_numerals(text)
    
    # Clean extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # If it looks like a time slot, normalize it
    if re.search(r'\d[\s_\-–—]+\d', text):
        text = normalize_time_format(text)
    
    return text


class TextProcessor:
    """
    Main processor: combines normalization, dedup, and cleaning.
    """
    
    def __init__(
        self,
        normalize_numerals_enabled: bool = True,
        dedup_enabled: bool = True,
        overlap_threshold: float = 0.6,
        lang_priority: List[str] | None = None,
    ):
        self.normalize_numerals_enabled = normalize_numerals_enabled
        self.dedup_enabled = dedup_enabled
        self.overlap_threshold = overlap_threshold
        self.lang_priority = lang_priority or ["ar", "en"]
    
    def process(self, lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process OCR lines: normalize, deduplicate, and clean.
        
        Returns:
            Processed list of lines.
        """
        # Step 1: Normalize all text
        if self.normalize_numerals_enabled:
            for line in lines:
                line["text"] = clean_ocr_text(line["text"])
        
        # Step 2: Deduplicate overlapping lines
        if self.dedup_enabled:
            lines = deduplicate_lines(
                lines,
                overlap_threshold=self.overlap_threshold,
                lang_priority=self.lang_priority,
            )

        # Step 3: Force structural ordering (image layout order)
        lines = sort_lines_by_layout(lines)
        
        # Reindex after dedup
        for i, line in enumerate(lines):
            line["index"] = i
        
        return lines
