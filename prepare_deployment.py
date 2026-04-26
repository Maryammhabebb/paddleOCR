#!/usr/bin/env python
"""
Deployment preparation and validation script
Run this before deploying to offline environment (e.g., bank PC)

Usage:
    python prepare_deployment.py
"""

import os
import sys
import shutil
import json
from pathlib import Path
from datetime import datetime


def check_python_version():
    """Verify Python version compatibility"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print(f"⚠️  Warning: Python {version.major}.{version.minor} detected")
        print("   Recommended: Python 3.10 or higher")
        return False
    print(f"✓ Python version {version.major}.{version.minor}.{version.micro} - OK")
    return True


def check_dependencies():
    """Verify all required packages are installed"""
    required = [
        'paddleocr',
        'paddle',
        'cv2',  # opencv-python
        'numpy',
        'PIL',  # pillow
        'fitz',  # pymupdf
    ]
    
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"❌ Missing dependencies:")
        for pkg in missing:
            print(f"   • {pkg}")
        print("\nInstall them with: pip install -r requirements.txt")
        return False
    
    print("✓ All dependencies installed - OK")
    return True


def check_cached_models():
    """Verify models are cached locally"""
    paddle_home = os.getenv('PADDLE_HOME')
    if not paddle_home:
        if sys.platform == 'win32':
            paddle_home = os.path.expanduser('~/.paddlex')
        else:
            paddle_home = os.path.expanduser('~/.paddlex')
    
    official_models = os.path.join(paddle_home, 'official_models')
    
    if not os.path.exists(official_models):
        print(f"❌ No cached models found at: {official_models}")
        print("   Run: python prepare_offline_models.py")
        return False
    
    models = os.listdir(official_models)
    print(f"✓ {len(models)} cached models found - OK")
    
    # Calculate size
    total_size = 0
    for model in models:
        model_path = os.path.join(official_models, model)
        for dirpath, dirnames, filenames in os.walk(model_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                total_size += os.path.getsize(filepath)
    
    size_mb = total_size / (1024 * 1024)
    print(f"  Total models size: {size_mb:.1f} MB")
    
    return True


def verify_project_structure():
    """Check project structure is complete"""
    project_root = Path(__file__).parent
    required_files = [
        'batch_process_adib.py',
        'offline_config.py',
        'prepare_offline_models.py',
        'requirements.txt',
        'ocr_core/__init__.py',
        'ocr_core/config.py',
        'ocr_core/ocr_engine.py',
        'ocr_core/ocr_pipeline.py',
    ]
    
    missing = []
    for file in required_files:
        path = project_root / file
        if not path.exists():
            missing.append(file)
    
    if missing:
        print(f"❌ Missing project files:")
        for file in missing:
            print(f"   • {file}")
        return False
    
    print(f"✓ Project structure verified - OK")
    return True


def bundle_models_to_project():
    """Copy cached models to project models directory"""
    project_root = Path(__file__).parent
    dest_models_dir = project_root / "models" / "official_models"
    
    # Get source models
    paddle_home = os.getenv('PADDLE_HOME')
    if not paddle_home:
        paddle_home = os.path.expanduser('~/.paddlex')
    
    src_models_dir = Path(paddle_home) / 'official_models'
    
    if not src_models_dir.exists():
        print(f"❌ Cannot find source models at: {src_models_dir}")
        return False
    
    # Create project models directory
    dest_models_dir.parent.mkdir(exist_ok=True)
    
    if dest_models_dir.exists():
        print(f"ℹ️  Models already bundled at: {dest_models_dir}")
        response = input("Override existing models? (y/n): ").strip().lower()
        if response not in ['y', 'yes']:
            return True
        shutil.rmtree(dest_models_dir)
    
    print(f"📋 Copying models from cache to project...")
    try:
        shutil.copytree(src_models_dir, dest_models_dir)
        print(f"✓ Models bundled to: {dest_models_dir}")
        return True
    except Exception as e:
        print(f"❌ Error copying models: {e}")
        return False


def create_deployment_package():
    """Create a ready-to-deploy package"""
    project_root = Path(__file__).parent
    deploy_dir = project_root / "deployment"
    
    if deploy_dir.exists():
        print(f"ℹ️  Deployment directory already exists: {deploy_dir}")
        return deploy_dir
    
    print(f"📦 Creating deployment package...")
    
    try:
        deploy_dir.mkdir()
        
        # Copy required files
        files_to_copy = [
            'batch_process_adib.py',
            'offline_config.py',
            'requirements.txt',
            'README.md',
            'OFFLINE_DEPLOYMENT_GUIDE.md',
        ]
        
        for file in files_to_copy:
            src = project_root / file
            if src.exists():
                shutil.copy2(src, deploy_dir / file)
        
        # Copy directories
        for dir_name in ['ocr_core', 'models']:
            src = project_root / dir_name
            if src.exists():
                dest = deploy_dir / dir_name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src, dest)
        
        print(f"✓ Deployment package created at: {deploy_dir}")
        return deploy_dir
    
    except Exception as e:
        print(f"❌ Error creating deployment package: {e}")
        return None


def create_deployment_info():
    """Create a deployment information file"""
    project_root = Path(__file__).parent
    info_file = project_root / "DEPLOYMENT_INFO.json"
    
    info = {
        'packaged_date': datetime.now().isoformat(),
        'python_version': f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        'platform': sys.platform,
        'instructions': {
            'step1': 'Copy entire deployment/ folder to target machine',
            'step2': 'No internet access required beyond this point',
            'step3': 'Run: python batch_process_adib.py',
        },
        'requirements': [
            'Python 3.9 or higher',
            'models/ directory with cached models',
            'No internet access needed'
        ]
    }
    
    try:
        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2)
        print(f"✓ Deployment info saved to: {info_file}")
        return True
    except Exception as e:
        print(f"❌ Error creating deployment info: {e}")
        return False


def main():
    """Run all deployment checks"""
    print("=" * 70)
    print("PaddleOCR Deployment Preparation Tool")
    print("=" * 70)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Cached Models", check_cached_models),
        ("Project Structure", verify_project_structure),
    ]
    
    all_passed = True
    for name, check_func in checks:
        try:
            result = check_func()
            if not result:
                all_passed = False
        except Exception as e:
            print(f"❌ {name}: {e}")
            all_passed = False
        print()
    
    if not all_passed:
        print("❌ Some checks failed. Please address the issues above.")
        return False
    
    # Proceed with bundling
    print("=" * 70)
    print("Preparing Deployment Package")
    print("=" * 70)
    print()
    
    if not bundle_models_to_project():
        return False
    
    deploy_dir = create_deployment_package()
    if not deploy_dir:
        return False
    
    create_deployment_info()
    
    print()
    print("=" * 70)
    print("✅ Deployment preparation complete!")
    print("=" * 70)
    print()
    print("📦 Ready to deploy:")
    print(f"   1. Copy '{deploy_dir.name}' folder to target machine")
    print("   2. No internet access required on target")
    print(f"   3. Run: python batch_process_adib.py")
    print()
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
