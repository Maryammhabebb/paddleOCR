# Offline Deployment Guide for PaddleOCR

## Problem

PaddleOCR downloads pre-trained models from the internet at runtime, making it infeasible for deployment on air-gapped systems (like bank PCs with no internet).

## Solution Overview

1. Pre-package all models on a machine with internet access
2. Copy the models directory to the deployment machine
3. Configure the app to use local models

---

## Step 1: Prepare Models (on machine WITH internet)

### Option A: Use provided `prepare_offline_models.py`

```bash
python prepare_offline_models.py
```

This will download and cache all required models.

### Option B: Manual Download

```python
from paddleocr import PaddleOCR

# Initialize for each language - this downloads models
for lang in ['ar', 'en']:
    ocr = PaddleOCR(lang=lang, device='cpu')
    print(f"Models for '{lang}' cached")
```

### Models Cache Location

- **Windows**: `C:\Users\{username}\.paddlex\official_models\`
- **Linux/Mac**: `~/.paddlex/official_models/`

Required models for this project:

- `PP-LCNet_x1_0_doc_ori` (document layout)
- `UVDoc` (document orientation)
- `PP-LCNet_x1_0_textline_ori` (text line orientation)
- `PP-OCRv5_server_det` (text detection)
- `arabic_PP-OCRv5_mobile_rec` (Arabic text recognition)
- `en_PP-OCRv5_mobile_rec` (English text recognition)

---

## Step 2: Bundle Models for Deployment

### Directory Structure

```
deployment/
├── paddleocr_project/
│   ├── ocr_core/
│   ├── batch_process_adib.py
│   ├── requirements.txt
│   └── ...
└── models/  ← Copy .paddlex here
    └── official_models/
        ├── PP-LCNet_x1_0_doc_ori/
        ├── UVDoc/
        ├── arabic_PP-OCRv5_mobile_rec/
        └── en_PP-OCRv5_mobile_rec/
```

### Copy Command (Windows PowerShell)

```powershell
# From machine with cached models
Copy-Item -Path "$env:USERPROFILE\.paddlex" -Destination "D:\Deployment\models" -Recurse -Force

# Or Linux/Mac
cp -r ~/.paddlex /path/to/deployment/models/
```

---

## Step 3: Configure App for Offline Mode

### Environment Variables to Set

```bash
# Windows (PowerShell)
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = "True"
$env:PADDLE_HOME = ".\models"  # Or absolute path

# Linux/Mac (bash)
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
export PADDLE_HOME=./models
```

### In Your Code

Update your config to use local models:

```python
from ocr_core.config import CPU_CONFIG

# Point to bundled models
CPU_CONFIG.model_dir = "./models/official_models"
```

---

## Step 4: Deploy to Target Machine

### Prerequisites on Target PC

- Python 3.10+ (CPU support doesn't require CUDA)
- No internet access required after deployment

### Deployment Steps

1. Copy entire project folder to target machine
2. Copy `models/` folder to same location as project
3. Install dependencies (requires internet only once):
   ```bash
   pip install -r requirements.txt
   ```
4. Run application:
   ```bash
   python batch_process_adib.py
   ```

---

## Troubleshooting

### Error: "Model files could not be found"

- Verify `models/official_models/` structure exists
- Check `PADDLE_HOME` environment variable is set
- Ensure all required models directories exist (listed above)

### Error: "Could not connect to model source"

- This warning is OK if models are cached locally
- Ignore if using `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`

### Models not found despite PADDLE_HOME set

- Check path is absolute or relative correctly
- Verify permissions to read model files
- Try setting `PADDLE_HOME` to absolute path

---

## File Sizes Reference

Total models size: ~500-700 MB (varies by version)

- Document model: ~50 MB
- Detection model: ~100 MB
- Arabic recognition: ~150 MB
- English recognition: ~150 MB

---

## Testing Offline Deployment

### Before taking to target machine:

```bash
# Simulate offline mode by temporarily renaming network adapters or:
# Set model_dir explicitly to verify it's used
python batch_process_adib.py  # Should NOT attempt internet access
```

### Verify models are being used from cache:

Look for these log messages when running:

```
Model files already exist. Using cached files.
✓ Model loaded for ar
✓ Model loaded for en
```

If you see "Creating model:" followed by download attempts, models are being downloaded instead of cached.
