# PaddleOCR Deployment Guide for Bank PCs (Offline + RTX 5090)

This guide explains how to deploy this project on bank PCs that have no internet access.

## 1. Scope

- Target environment: Windows bank PCs with no internet
- GPU: NVIDIA RTX 5090
- OCR languages: Arabic and English
- Model source: local files only (no runtime download)

## 2. What You Prepare on the Internet-Connected Machine

Run these commands from the project root:

```powershell
python prepare_offline_models.py
python prepare_deployment.py
```

What this does:

- Downloads and caches all required PaddleOCR models
- Bundles models under the project for offline use
- Creates a deployment-ready folder

## 3. Files/Folders to Transfer to the Bank PC

Copy the generated deployment folder (or project folder) with this structure:

```text
paddleOCR/
  batch_process_adib.py
  offline_config.py
  requirements.txt
  ocr_core/
  models/
    official_models/
      PP-LCNet_x1_0_doc_ori/
      UVDoc/
      PP-LCNet_x1_0_textline_ori/
      PP-OCRv5_server_det/
      arabic_PP-OCRv5_mobile_rec/
      en_PP-OCRv5_mobile_rec/
```

Important: `models/official_models` must exist exactly as shown.

## 4. Bank PC Prerequisites

Install on the bank PC (one-time setup):

1. Python 3.10+ (recommended)
2. NVIDIA driver compatible with RTX 5090
3. CUDA toolkit + cuDNN compatible with your Paddle GPU wheel
4. Python dependencies from this project

## 5. Install Dependencies on Bank PC

From project root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install paddle-gpu
```

If your environment requires a specific Paddle GPU version, install that exact version instead of generic `paddle-gpu`.

## 6. Force Offline Mode

In the same PowerShell session before running OCR:

```powershell
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = "True"
```

This prevents Paddle from attempting to check online model sources. Since only bundled models exist on the bank PC (no internet cache), this is essential.

### Why Models Load from Different Locations

- **On your dev machine**: Paddle finds cached models in `C:\Users\ziada\.paddlex\` and prefers them
- **On bank PC**: No user cache exists, so Paddle MUST use bundled `models/official_models/`

This is expected behavior. The bundled models serve as the fallback/offline source.

## 7. Enable GPU (RTX 5090)

Your `offline_config.py` defaults to CPU for broad compatibility. Enable GPU for RTX 5090 with one of these options:

### Option A: Edit `offline_config.py` Before Deployment

```python
# In offline_config.py, line 27:
device='gpu:0',  # Change from 'cpu' to 'gpu:0'
```

Then deploy to bank PC.

### Option B: Override at Runtime

Create a file `run_with_gpu.py`:

```python
from offline_config import OFFLINE_CONFIG
OFFLINE_CONFIG.device = 'gpu:0'

# Now run your batch processing
from batch_process_adib import process_folder
process_folder()
```

Then run: `python run_with_gpu.py`

## 8. Run OCR on Bank PC

```powershell
python batch_process_adib.py
```

## 9. Validate It Is Using Local Models and GPU

Expected signs in logs:

- `Model files already exist. Using cached files.`
- `Model loaded for ar`
- `Model loaded for en`
- no download attempts

Optional GPU check:

```powershell
python -c "import paddle; print(paddle.device.get_device())"
```

Expected output should be `gpu:0`.

## 10. Troubleshooting

### Problem: It still tries to download models

- Confirm `models/official_models` exists
- Confirm both env vars are set in the same shell session
- Confirm `model_dir` points to local models path

### Problem: GPU not detected (falls back to CPU)

- Verify NVIDIA driver is installed and GPU visible in Device Manager
- Verify CUDA/cuDNN and Paddle GPU wheel compatibility
- Reinstall matching `paddle-gpu` version

### Problem: Model path not found

- Confirm project root is current working directory
- Confirm `PADDLE_HOME` is `.\models`
- Confirm folder names are not modified

## 11. Operational Checklist (Bank Rollout)

1. Package created successfully on internet machine
2. `models/official_models` included in deployment
3. Dependencies installed on bank PC
4. Offline env variables set before run
5. GPU mode enabled (`gpu:0`)
6. Test run completed on one sample document
7. Batch run completed on real bank documents
