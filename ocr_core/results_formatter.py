"""Format and filter OCR results for clean output"""
import json
import re
from typing import Dict, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class ResultsFormatter:
    """Format OCR results for readable output"""
    
    CONFIDENCE_THRESHOLD = 0.9
    
    @staticmethod
    def fix_date_format(text: str) -> str:
        """
        Fix dates that are missing slashes/dashes
        Converts: ٢٠٢٦٢٠٢٥ → ٢٠٢٦/٢٠٢٥
        Handles both Arabic and English numerals
        """
        # Arabic numerals: ٠-٩
        # English numerals: 0-9
        
        # Pattern 1: Two 4-digit Arabic years without separator (YYYYYYYY → YYYY/YYYY)
        text = re.sub(r'([٢٠-٩]{4})([٢٠-٩]{4})', r'\1/\2', text)
        
        # Pattern 2: Two 4-digit English years without separator (YYYYYYYY → YYYY/YYYY)
        text = re.sub(r'(20[0-9]{2})(20[0-9]{2})', r'\1/\2', text)
        
        # Pattern 3: Fix dates like "٢٠٢٥١٠١" → "٢٠٢٥/١٠/١"
        text = re.sub(r'(٢٠\d{2})(\d{2})(\d{1,2})([^٠-٩]|$)', r'\1/\2/\3\4', text)
        
        # Pattern 4: English dates like "20251010" → "2025/10/10"
        text = re.sub(r'(20\d{2})(\d{2})(\d{2})([^0-9]|$)', r'\1/\2/\3\4', text)
        
        return text
    
    @staticmethod
    def extract_high_confidence(ocr_results: Dict, threshold: float = 0.9) -> Dict:
        """
        Extract only high-confidence results
        
        Args:
            ocr_results: Raw OCR results from batch processor
            threshold: Confidence threshold (default 0.9)
            
        Returns:
            Filtered results with only high-confidence text
        """
        high_conf = {
            'metadata': {
                'threshold': threshold,
                'total_results': 0,
                'high_confidence_results': 0
            },
            'documents': []
        }
        
        for doc in ocr_results.get('documents', []):
            if doc['status'] != 'success':
                continue
            
            doc_results = {
                'path': doc['document']['path'],
                'total_blocks': 0,
                'high_confidence_blocks': 0,
                'text_blocks': [],
                'method': 'unknown'  # Track how this was processed
            }
            
            # Case 1: Image with OCR results (has raw_ocr)
            if 'raw_ocr' in doc:
                doc_results['method'] = 'ocr'
                all_results = doc['raw_ocr'].get('arabic_results', []) + doc['raw_ocr'].get('english_results', [])
                
                for result in all_results:
                    conf = result.get('confidence', 0)
                    high_conf['metadata']['total_results'] += 1
                    doc_results['total_blocks'] += 1
                    
                    if conf >= threshold:
                        text = ResultsFormatter.fix_date_format(result.get('text', ''))
                        doc_results['text_blocks'].append({
                            'text': text,
                            'confidence': conf,
                            'language': result.get('language', 'unknown')
                        })
                        high_conf['metadata']['high_confidence_results'] += 1
                        doc_results['high_confidence_blocks'] += 1
            
            # Case 2: PDF with extracted text (has combined_text)
            elif 'combined_text' in doc:
                doc_results['method'] = 'text_extraction'
                text = doc.get('combined_text', '')
                if text:
                    # For PDFs, we don't have per-block confidence, so we include the whole text
                    # with a note that it's extracted text (assumed high quality)
                    fixed_text = ResultsFormatter.fix_date_format(text)
                    doc_results['text_blocks'].append({
                        'text': fixed_text,
                        'confidence': 0.99,  # Set high confidence for extracted text
                        'method': 'text_extraction'
                    })
                    high_conf['metadata']['total_results'] += 1
                    high_conf['metadata']['high_confidence_results'] += 1
                    doc_results['total_blocks'] = 1
                    doc_results['high_confidence_blocks'] = 1
            
            if doc_results['text_blocks']:  # Only add docs that have content
                high_conf['documents'].append(doc_results)
        
        return high_conf
    
    @staticmethod
    def format_clean_text(high_conf_results: Dict, include_confidence: bool = False, simple: bool = False) -> str:
        """
        Format high-confidence results as clean readable text
        
        Args:
            high_conf_results: Output from extract_high_confidence
            include_confidence: Include confidence scores
            simple: If True, just output text lines without headers
            
        Returns:
            Formatted text string
        """
        lines = []
        
        if simple:
            # Simple format: just text lines separated by newlines
            for doc in high_conf_results['documents']:
                for block in doc['text_blocks']:
                    text = block['text']
                    if include_confidence:
                        lines.append(f"{text} [{block['confidence']:.2f}]")
                    else:
                        lines.append(text)
        else:
            # Detailed format: with document headers and statistics
            for doc in high_conf_results['documents']:
                lines.append(f"\n{'='*80}")
                lines.append(f"FILE: {doc['path']}")
                lines.append(f"High Confidence Results: {doc['high_confidence_blocks']}/{doc['total_blocks']}")
                lines.append(f"{'='*80}\n")
                
                for block in doc['text_blocks']:
                    text = block['text']
                    if include_confidence:
                        lines.append(f"{text} [{block['confidence']:.2f}]")
                    else:
                        lines.append(text)
        
        return "\n".join(lines)
    
    @staticmethod
    def save_high_confidence_results(ocr_results: Dict, output_dir: str = "batch_results", 
                                    threshold: float = 0.9):
        """
        Save high-confidence results to files
        
        Args:
            ocr_results: Full OCR batch results
            output_dir: Directory to save results
            threshold: Confidence threshold
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Extract high confidence
        high_conf = ResultsFormatter.extract_high_confidence(ocr_results, threshold)
        
        # Save as JSON
        json_file = output_path / f"high_confidence_{int(threshold*100)}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(high_conf, f, ensure_ascii=False, indent=2)
        logger.info(f"✓ High-confidence JSON saved: {json_file}")
        
        # Save as simple clean text (just lines, no headers)
        clean_text = ResultsFormatter.format_clean_text(high_conf, simple=True)
        txt_file = output_path / f"high_confidence_{int(threshold*100)}.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(clean_text)
        logger.info(f"✓ Clean text saved: {txt_file}")
        
        # Save with document headers and confidence scores
        detailed_text = ResultsFormatter.format_clean_text(high_conf, include_confidence=True, simple=False)
        detail_file = output_path / f"high_confidence_{int(threshold*100)}_detailed.txt"
        with open(detail_file, 'w', encoding='utf-8') as f:
            f.write(detailed_text)
        logger.info(f"✓ Detailed results saved: {detail_file}")
        
        # Print summary
        total = high_conf['metadata']['total_results']
        high = high_conf['metadata']['high_confidence_results']
        pct = (high / total * 100) if total > 0 else 0
        print(f"\n📊 High Confidence Results (>{threshold*100:.0f}%)")
        print(f"   Total blocks: {total}")
        print(f"   High confidence: {high} ({pct:.1f}%)")
        print(f"   Saved to: {output_path}/\n")
