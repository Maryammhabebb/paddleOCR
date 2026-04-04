"""
Production OCR Pipeline Test
Test the complete OCR pipeline with preprocessing, multi-language OCR, and post-processing
"""
import logging
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from ocr_core import OCRPipeline, CPU_CONFIG, GPU_CONFIG

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def process_documents_folder(folder_path):
    """Process all documents in a folder"""
    print("\n" + "="*70)
    print("PRODUCTION OCR PIPELINE - BATCH PROCESSING")
    print("="*70)
    
    # Initialize pipeline (CPU mode for Mac testing)
    pipeline = OCRPipeline(config=CPU_CONFIG)
    
    # Show pipeline configuration
    print("\nPipeline Configuration:")
    print(f"  Languages: {CPU_CONFIG.languages}")
    print(f"  Preprocessing: Denoise={CPU_CONFIG.enable_denoising}, "
          f"Deskew={CPU_CONFIG.enable_deskew}, "
          f"Contrast Enhancement={CPU_CONFIG.enable_contrast_enhancement}")
    
    folder = Path(folder_path)
    
    # Check if folder exists
    if not folder.exists():
        print(f"\n⚠️  Warning: Folder '{folder}' not found")
        print("Creating folder for you...")
        folder.mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {folder}")
        print(f"📌 Put your documents in: {folder}")
        print("   Supported formats: .jpg, .png, .bmp, .tiff, .gif, .pdf")
        return
    
    # Find all document files
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.gif', '.pdf')
    documents = [f for f in folder.iterdir() if f.suffix.lower() in supported_formats]
    
    if not documents:
        print(f"\n⚠️  No documents found in '{folder}'")
        print("📌 Add documents to the folder:")
        print("   Supported formats: .jpg, .png, .bmp, .tiff, .gif, .pdf")
        return
    
    documents.sort()
    print(f"\n📂 Found {len(documents)} document(s) to process")
    print("-" * 70)
    
    # Results directory
    results_dir = Path(__file__).parent.parent / "samples" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each document
    total_blocks = 0
    total_time = 0
    
    for idx, doc_path in enumerate(documents, 1):
        print(f"\n[{idx}/{len(documents)}] 📄 Processing: {doc_path.name}")
        print("-" * 70)
        
        try:
            result = pipeline.process_image(doc_path, save_processed=True)
            
            if result['status'] == 'success':
                print("✓ SUCCESS")
                
                # Extract text
                final_text = result['final_text']
                if final_text:
                    print(f"  Text blocks: {len(final_text.split(chr(10)))}")
                
                # Statistics
                stats = result['statistics']
                ocr_stats = stats.get('ocr', {})
                
                blocks = ocr_stats.get('total_blocks', 0)
                confidence = ocr_stats.get('average_confidence', 0)
                processing_time = result['document']['processed_time_seconds']
                
                total_blocks += blocks
                total_time += processing_time
                
                print(f"  Blocks: {blocks} | Confidence: {confidence:.1%} | Time: {processing_time:.1f}s")
                
                # Save results
                output_json = results_dir / (doc_path.stem + '_results.json')
                with open(output_json, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                
                # Save extracted text
                output_txt = results_dir / (doc_path.stem + '_extracted.txt')
                with open(output_txt, 'w', encoding='utf-8') as f:
                    f.write(final_text)
                
                print(f"  💾 Saved: {output_json.name}")
                print(f"  💾 Saved: {output_txt.name}")
                
            else:
                print(f"✗ FAILED: {result.get('error', 'Unknown error')}")
        
        except Exception as e:
            print(f"✗ ERROR: {str(e)}")
    
    # Summary
    print("\n" + "="*70)
    print("BATCH PROCESSING SUMMARY")
    print("="*70)
    print(f"✅ Processed: {len(documents)} documents")
    print(f"📊 Total blocks extracted: {total_blocks}")
    print(f"⏱️  Total processing time: {total_time:.1f}s")
    avg_time = total_time / len(documents) if documents else 0
    print(f"📈 Average time per document: {avg_time:.1f}s")
    print(f"📁 Results saved to: {results_dir}")
    print("="*70 + "\n")


def main():
    # Process documents from adib_documents folder
    docs_folder = Path(__file__).parent.parent / "adib_documents"
    process_documents_folder(docs_folder)

if __name__ == "__main__":
    main()