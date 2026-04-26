"""
Extract text-only output from OCR results JSON for comparison
Useful for quick text review without all the metadata
"""
import json
import logging
import re
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)

def format_text_for_readability(text: str, max_line_length: int = 90) -> str:
    """
    Format extracted text with proper line breaks for readability
    
    Args:
        text: Raw extracted text
        max_line_length: Maximum characters per line
        
    Returns:
        Formatted text with line breaks
    """
    # Clean up excessive whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Split on common sentence/phrase boundaries
    # Look for patterns that likely indicate new sections/paragraphs
    sentences = re.split(r'(?<=[.!?])\s+|(?<=[:])\s+', text)
    
    formatted_lines = []
    current_paragraph = []
    current_length = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # If sentence is too long, break it into chunks
        if len(sentence) > max_line_length:
            # Try to break at word boundaries
            words = sentence.split()
            line = ""
            for word in words:
                if len(line) + len(word) + 1 <= max_line_length:
                    line += word + " "
                else:
                    if line.strip():
                        formatted_lines.append(line.strip())
                    line = word + " "
            if line.strip():
                formatted_lines.append(line.strip())
        else:
            # Check if adding this sentence exceeds line length
            if current_length + len(sentence) + 1 > max_line_length:
                if current_paragraph:
                    formatted_lines.append(" ".join(current_paragraph))
                current_paragraph = [sentence]
                current_length = len(sentence)
            else:
                current_paragraph.append(sentence)
                current_length += len(sentence) + 1
    
    # Add any remaining paragraph
    if current_paragraph:
        formatted_lines.append(" ".join(current_paragraph))
    
    # Add separators for clarity
    formatted_text = "\n\n".join(formatted_lines)
    
    return formatted_text


def extract_text_from_json(json_file: str, output_file: str = None, format_output: bool = True) -> str:
    """
    Extract just the text from OCR results JSON
    
    Args:
        json_file: Path to OCR results JSON file
        output_file: Optional output file to save text
        format_output: Whether to format text with line breaks for readability
        
    Returns:
        Extracted text as string
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        # Extract text from final_text field (if single image result)
        if 'final_text' in results:
            text = results['final_text']
        # Or from combined_text field (if PDF result)
        elif 'combined_text' in results:
            text = results['combined_text']
        # Or from processed/full_text field
        elif 'processed' in results and 'full_text' in results['processed']:
            text = results['processed']['full_text']
        else:
            # Try to find anytext-like field
            text = ""
            for key in results.keys():
                if isinstance(results[key], str) and len(results[key]) > 100:
                    text = results[key]
                    break
        
        if not text:
            logger.warning("No text field found in JSON results")
            return ""
        
        # Format text for readability
        if format_output:
            text = format_text_for_readability(text)
        
        # Save to file if requested
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(text)
            logger.info(f"Text saved to: {output_file}")
        
        return text
        
    except Exception as e:
        logger.error(f"Failed to extract text: {e}")
        return ""


def compare_texts(original_file: str, extracted_file: str, output_file: str = None) -> Dict:
    """
    Compare original text with extracted text
    
    Args:
        original_file: Path to original text file
        extracted_file: Path to extracted text file
        output_file: Optional output file for comparison report
        
    Returns:
        Comparison statistics
    """
    try:
        with open(original_file, 'r', encoding='utf-8') as f:
            original = f.read()
        
        with open(extracted_file, 'r', encoding='utf-8') as f:
            extracted = f.read()
        
        # Simple metrics
        original_lines = original.strip().split('\n')
        extracted_lines = extracted.strip().split('\n')
        
        comparison = {
            'original_length': len(original),
            'extracted_length': len(extracted),
            'original_lines': len(original_lines),
            'extracted_lines': len(extracted_lines),
            'character_difference': abs(len(original) - len(extracted)),
            'line_difference': abs(len(original_lines) - len(extracted_lines)),
            'match_percentage': round((min(len(original), len(extracted)) / max(len(original), len(extracted)) * 100), 2) if max(len(original), len(extracted)) > 0 else 0
        }
        
        print("\n" + "="*70)
        print("TEXT COMPARISON REPORT")
        print("="*70)
        print(f"Original text length: {comparison['original_length']} characters ({comparison['original_lines']} lines)")
        print(f"Extracted text length: {comparison['extracted_length']} characters ({comparison['extracted_lines']} lines)")
        print(f"Character difference: {comparison['character_difference']}")
        print(f"Line difference: {comparison['line_difference']}")
        print(f"Approximate match: {comparison['match_percentage']}%")
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(comparison, f, ensure_ascii=False, indent=2)
            logger.info(f"Comparison report saved to: {output_file}")
        
        return comparison
        
    except Exception as e:
        logger.error(f"Failed to compare texts: {e}")
        return {}


if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python extract_text.py <json_file> [output_file]")
        print("\nExample:")
        print("  python extract_text.py test_mix_results.json test_mix_extracted.txt")
        sys.exit(1)
    
    json_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else f"{Path(json_file).stem}_extracted.txt"
    
    text = extract_text_from_json(json_file, output_file)
    print(f"\n✓ Extracted {len(text)} characters from {json_file}")
    print(f"✓ Saved to {output_file}")
