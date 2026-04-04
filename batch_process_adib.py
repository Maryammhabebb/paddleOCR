#!/usr/bin/env python
"""
Simple batch processor for adib_documents folder
Run with: python batch_process_adib.py
"""

import os
import json
import time
from pathlib import Path
from ocr_core.ocr_pipeline import OCRPipeline
from ocr_core.config import CPU_CONFIG
from ocr_core.results_formatter import ResultsFormatter

def process_folder(folder_path="adib_documents"):
    """Process all documents in a folder."""
    
    # Get all document files
    supported_formats = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff'}
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"❌ Folder not found: {folder_path}")
        return
    
    files = [f for f in folder.iterdir() 
             if f.suffix.lower() in supported_formats]
    
    if not files:
        print(f"❌ No supported documents found in {folder_path}")
        print(f"   Supported formats: {', '.join(supported_formats)}")
        return
    
    print(f"\n📄 Found {len(files)} documents to process\n")
    
    # Enable preprocessing for better OCR quality on scanned documents
    # This prevents garbled text and improves confidence scores significantly
    config = CPU_CONFIG
    config.enable_denoising = True
    config.enable_deskew = True
    config.enable_contrast_enhancement = True
    
    # Process documents with full preprocessing pipeline
    # This ensures better text recognition and accuracy for scanned documents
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
        print(f"\n[{idx}/{len(files)}] Processing: {filename}")
        print(f"⏳ Started at {time.strftime('%H:%M:%S')}")
        
        doc_start = time.time()
        # Use process_document() which auto-detects PDF vs image
        result = pipeline.process_document(str(file_path), save_processed=False)
        doc_time = time.time() - doc_start
        
        results['documents'].append(result)
        
        if result['status'] == 'success':
            results['successful'] += 1
            # Extract confidence based on document type
            if 'statistics' in result:
                if 'ocr' in result['statistics']:
                    # Image result
                    conf = result['statistics']['ocr'].get('average_confidence', 0)
                    blocks = result['statistics']['ocr'].get('total_blocks', 0)
                elif 'average_confidence' in result['statistics']:
                    # PDF result
                    conf = result['statistics'].get('average_confidence', 0)
                    blocks = result['statistics'].get('total_blocks', 0)
                else:
                    conf = 0
                    blocks = 0
                if conf > 0:
                    confidences.append(conf)
                print(f"✅ Success: {blocks} blocks | Confidence: {conf:.2f} | Time: {doc_time:.1f}s")
            else:
                print(f"✅ Success | Time: {doc_time:.1f}s")
        else:
            results['failed'] += 1
            error = result.get('error', 'Unknown error')
            print(f"❌ Failed: {error}")
    
    total_time = time.time() - start_time
    
    # Calculate actual average confidence from collected values
    if confidences:
        results['average_confidence'] = sum(confidences) / len(confidences)
    else:
        results['average_confidence'] = 0
    
    results['processing_time_seconds'] = round(total_time, 2)
    
    # Display results
    print("=" * 70)
    print("BATCH PROCESSING RESULTS")
    print("=" * 70)
    print(f"Total: {results['total_documents']}")
    print(f"Successful: {results['successful']}")
    print(f"Failed: {results['failed']}")
    print(f"Average confidence: {results['average_confidence']:.3f}")
    print(f"Total time: {results['processing_time_seconds']}s")
    print("=" * 70)
    
    # Per-document details
    for doc_result in results['documents']:
        status = doc_result['status']
        path = doc_result['document']['path']
        filename = Path(path).name
        
        if status == 'success':
            # Handle both image and PDF results
            if 'statistics' in doc_result:
                if 'ocr' in doc_result['statistics']:
                    blocks = doc_result['statistics']['ocr'].get('total_blocks', 0)
                    confidence = doc_result['statistics']['ocr'].get('average_confidence', 0)
                else:
                    blocks = doc_result['statistics'].get('total_blocks', 0)
                    confidence = doc_result['statistics'].get('average_confidence', 0)
                print(f"✅ {filename}: {blocks} blocks, confidence {confidence:.2f}")
            else:
                print(f"✅ {filename}: processed successfully")
        else:
            error = doc_result.get('error', 'Unknown error')
            print(f"❌ {filename}: {error}")
    
    print("=" * 70)
    
    # Save results
    output_file = "batch_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n💾 Full results saved to: {output_file}")
    
    # Extract and save high-confidence results (>80% confidence)
    print("\n📊 Extracting high-confidence results (>80%)...")
    ResultsFormatter.save_high_confidence_results(results, output_dir="batch_results", threshold=0.8)

if __name__ == "__main__":
    process_folder()
