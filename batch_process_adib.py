#!/usr/bin/env python
"""
Simple batch processor for adib_documents folder
Run with: python batch_process_adib.py
"""

import os
import json
import time
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from ocr_core.ocr_pipeline import OCRPipeline
from ocr_core.config import CPU_CONFIG
from ocr_core.results_formatter import ResultsFormatter
from offline_config import OFFLINE_CONFIG


def _parse_bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_gpu_devices() -> list[str]:
    """Get GPU device list from env, e.g. gpu:0,gpu:1."""
    devices_raw = os.getenv("PADDLE_OCR_GPU_DEVICES", "").strip()
    if devices_raw:
        devices = [d.strip() for d in devices_raw.split(",") if d.strip()]
        return devices

    single_device = os.getenv("PADDLE_OCR_DEVICE", "").strip()
    if single_device.lower().startswith("gpu"):
        return [single_device]

    return []


def _chunk_files_round_robin(files: list[Path], chunk_count: int) -> list[list[str]]:
    chunks = [[] for _ in range(chunk_count)]
    for idx, file_path in enumerate(files):
        chunks[idx % chunk_count].append(str(file_path))
    return [chunk for chunk in chunks if chunk]


def _worker_process_documents(file_paths: list[str], device: str) -> list[dict]:
    """Worker function executed in a separate process."""
    # Import locally for Windows process-spawn compatibility.
    from offline_config import OFFLINE_CONFIG
    from ocr_core.ocr_pipeline import OCRPipeline

    config = deepcopy(OFFLINE_CONFIG)
    config.device = device
    config.enable_denoising = True
    config.enable_deskew = True
    config.enable_contrast_enhancement = True

    pipeline = OCRPipeline(config=config)
    worker_results = []

    for file_path in file_paths:
        doc_start = time.time()
        result = pipeline.process_document(file_path, save_processed=False)
        worker_results.append({
            'file_path': file_path,
            'result': result,
            'duration_seconds': round(time.time() - doc_start, 2),
        })

    return worker_results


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
    
    sorted_files = sorted(files)
    processed_by_path = {}

    # Multi-GPU mode is optional and only useful for multi-document batches.
    multi_gpu_enabled = _parse_bool_env("PADDLE_OCR_MULTI_GPU", False)
    gpu_devices = _get_gpu_devices()

    if multi_gpu_enabled and len(gpu_devices) > 1 and len(sorted_files) > 1:
        chunks = _chunk_files_round_robin(sorted_files, len(gpu_devices))
        worker_jobs = list(zip(chunks, gpu_devices[:len(chunks)]))

        print(f"🚀 Multi-GPU mode enabled: {', '.join(device for _, device in worker_jobs)}")
        print(f"   Distributing {len(sorted_files)} documents across {len(worker_jobs)} workers")

        with ProcessPoolExecutor(max_workers=len(worker_jobs)) as executor:
            future_map = {
                executor.submit(_worker_process_documents, chunk, device): (device, chunk)
                for chunk, device in worker_jobs
            }

            for future in as_completed(future_map):
                device, chunk = future_map[future]
                try:
                    worker_results = future.result()
                    for item in worker_results:
                        processed_by_path[item['file_path']] = item
                except Exception as e:
                    print(f"❌ Worker on {device} failed: {e}")
                    for file_path in chunk:
                        processed_by_path[file_path] = {
                            'file_path': file_path,
                            'duration_seconds': 0,
                            'result': {
                                'status': 'error',
                                'error': f'Worker on {device} failed: {e}',
                                'document': {'path': file_path}
                            }
                        }
    else:
        # Use offline config for deployment (uses bundled local models + optional GPU).
        config = OFFLINE_CONFIG
        config.enable_denoising = True
        config.enable_deskew = True
        config.enable_contrast_enhancement = True

        # Process documents with full preprocessing pipeline.
        pipeline = OCRPipeline(config=config)

        for file_path in sorted_files:
            doc_start = time.time()
            result = pipeline.process_document(str(file_path), save_processed=False)
            processed_by_path[str(file_path)] = {
                'file_path': str(file_path),
                'result': result,
                'duration_seconds': round(time.time() - doc_start, 2),
            }
    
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
    
    for idx, file_path in enumerate(sorted_files, 1):
        filename = Path(file_path).name
        print(f"\n[{idx}/{len(files)}] Processing: {filename}")
        print(f"⏳ Started at {time.strftime('%H:%M:%S')}")

        item = processed_by_path.get(str(file_path), {
            'result': {
                'status': 'error',
                'error': 'No result returned by worker',
                'document': {'path': str(file_path)}
            },
            'duration_seconds': 0,
        })
        result = item['result']
        doc_time = item.get('duration_seconds', 0)
        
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
