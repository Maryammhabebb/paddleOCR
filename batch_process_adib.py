#!/usr/bin/env python
"""Simple batch processor - processes all documents in a folder"""

import json
import time
from pathlib import Path
from ocr_core.ocr_pipeline import OCRPipeline
from ocr_core.config import CPU_CONFIG
from ocr_core.postprocessing import ResultsFormatter

def process_folder(folder_path="adib_documents"):
    """Process all documents in a folder."""
    
    supported_formats = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff'}
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"❌ Folder not found: {folder_path}")
        return
    
    files = [f for f in folder.iterdir() if f.suffix.lower() in supported_formats]
    
    if not files:
        print(f"❌ No supported documents found in {folder_path}")
        return
    
    print(f"\n📄 Processing {len(files)} documents\n")
    
    config = CPU_CONFIG
    config.enable_denoising = True
    config.enable_deskew = True
    config.enable_contrast_enhancement = True
    pipeline = OCRPipeline(config=config)
    
    results = {
        'total_documents': len(files),
        'successful': 0,
        'failed': 0,
        'average_confidence': 0,
        'documents': [],
        'processing_time_seconds': 0
    }
    
    start_time = time.time()
    confidences = []
    
    for idx, file_path in enumerate(sorted(files), 1):
        filename = Path(file_path).name
        print(f"[{idx}/{len(files)}] {filename}...", end=" ", flush=True)
        
        doc_start = time.time()
        result = pipeline.process_document(str(file_path), save_processed=False)
        doc_time = time.time() - doc_start
        
        results['documents'].append(result)
        
        if result['status'] == 'success':
            results['successful'] += 1
            if 'statistics' in result:
                stats = result['statistics']
                conf = stats.get('average_confidence', stats.get('ocr', {}).get('average_confidence', 0))
                if conf > 0:
                    confidences.append(conf)
            print(f"✅ ({doc_time:.1f}s)")
        else:
            results['failed'] += 1
            print(f"❌")
    
    total_time = time.time() - start_time
    results['average_confidence'] = sum(confidences) / len(confidences) if confidences else 0
    results['processing_time_seconds'] = round(total_time, 2)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Total: {results['total_documents']} | Success: {results['successful']} | Failed: {results['failed']}")
    print(f"Avg Confidence: {results['average_confidence']:.3f} | Time: {results['processing_time_seconds']}s")
    print(f"{'='*60}\n")
    
    # Save results
    output_file = "batch_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"💾 Results saved to: {output_file}")
    
    # Extract high-confidence results
    print("📊 Extracting high-confidence results (>80%)...")
    ResultsFormatter.save_high_confidence_results(results, output_dir="batch_results", threshold=0.8)


if __name__ == "__main__":
    process_folder("adib_documents")
