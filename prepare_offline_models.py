#!/usr/bin/env python
"""
Prepare offline models for PaddleOCR deployment
Run on a machine with internet access to cache all required models locally

Usage:
    python prepare_offline_models.py
    
This script will:
1. Download all required language models
2. Cache them in the default `.paddlex` directory  
3. Generate a summary of cached models
4. Provide instructions for deployment
"""

import os
import sys
from pathlib import Path
import shutil

def prepare_models():
    """Download and cache all required models"""
    models_to_prepare = ['ar', 'en']
    
    print("=" * 70)
    print("PaddleOCR Offline Model Preparation Tool")
    print("=" * 70)
    print()
    print("ℹ️  This script will download all required models for offline deployment.")
    print("   Internet access is required during this process.")
    print()
    
    # Check if paddleocr is installed
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        print("❌ Error: paddleocr is not installed")
        print("   Install it first: pip install paddleocr")
        return False
    
    # Get cache directory
    paddle_home = os.getenv('PADDLE_HOME')
    if not paddle_home:
        if sys.platform == 'win32':
            paddle_home = os.path.expanduser('~/.paddlex')
        else:
            paddle_home = os.path.expanduser('~/.paddlex')
    
    print(f"📁 Models will be cached to: {paddle_home}")
    print()
    
    # Enable offline mode flags
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["FLAGS_enable_pir_api"] = "0"
    os.environ["FLAGS_enable_pir_in_executor"] = "0"
    
    # Download models for each language
    for lang in models_to_prepare:
        print(f"⏳ Downloading models for '{lang}'...")
        try:
            ocr = PaddleOCR(
                lang=lang,
                device='cpu',
                enable_mkldnn=False,
                enable_cinn=False
            )
            print(f"   ✓ Models for '{lang}' successfully cached")
        except Exception as e:
            print(f"   ❌ Error downloading models for '{lang}': {e}")
            return False
        print()
    
    # Verify cached models
    official_models_dir = os.path.join(paddle_home, 'official_models')
    if os.path.exists(official_models_dir):
        cached_models = os.listdir(official_models_dir)
        print("✓ Cached Models Summary")
        print("-" * 70)
        for model in sorted(cached_models):
            model_path = os.path.join(official_models_dir, model)
            size_mb = get_dir_size(model_path) / (1024 * 1024)
            print(f"  • {model:<45} ({size_mb:>7.1f} MB)")
        
        total_size = get_dir_size(official_models_dir) / (1024 * 1024)
        print("-" * 70)
        print(f"  Total models size: {total_size:.1f} MB")
    
    print()
    print("=" * 70)
    print("✅ Models successfully prepared for offline deployment!")
    print("=" * 70)
    print()
    print("📦 Next Steps for Deployment:")
    print("-" * 70)
    print(f"1. Copy the following directory to your deployment machine:")
    print(f"   Source: {paddle_home}")
    print(f"   Destination: <project>/models")
    print()
    print("2. Set environment variable before running the app:")
    if sys.platform == 'win32':
        print(f"   PowerShell: $env:PADDLE_HOME = '.\\models'")
    else:
        print(f"   Bash: export PADDLE_HOME=./models")
    print()
    print("3. Run your application (no internet required):")
    print("   python batch_process_adib.py")
    print()
    
    return True


def get_dir_size(path):
    """Calculate total directory size in bytes"""
    total = 0
    try:
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total += os.path.getsize(filepath)
    except Exception as e:
        print(f"  Warning: Could not calculate size: {e}")
    return total


def copy_models_to_project(project_models_path=None):
    """Helper function to copy cached models to project directory"""
    if project_models_path is None:
        project_models_path = Path(__file__).parent / "models"
    
    paddle_home = os.getenv('PADDLE_HOME')
    if not paddle_home:
        paddle_home = os.path.expanduser('~/.paddlex')
    
    official_models = os.path.join(paddle_home, 'official_models')
    
    if not os.path.exists(official_models):
        print(f"❌ No cached models found at {official_models}")
        return False
    
    os.makedirs(project_models_path, exist_ok=True)
    dest_models = os.path.join(project_models_path, 'official_models')
    
    print(f"📋 Copying models from {official_models}")
    print(f"   to {dest_models}")
    
    try:
        if os.path.exists(dest_models):
            shutil.rmtree(dest_models)
        shutil.copytree(official_models, dest_models)
        print("✓ Models copied successfully")
        return True
    except Exception as e:
        print(f"❌ Error copying models: {e}")
        return False


if __name__ == "__main__":
    success = prepare_models()
    
    if success:
        # Ask if user wants to copy to project
        response = input("\nCopy models to project directory? (y/n): ").strip().lower()
        if response in ['y', 'yes']:
            copy_models_to_project()
    
    sys.exit(0 if success else 1)
