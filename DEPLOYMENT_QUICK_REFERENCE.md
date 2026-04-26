# Offline Deployment — How It Works

## Current Status ✅

Your project is now configured for **offline bank PC deployment** with GPU support.

## Development Machine vs. Bank PC

### On Your Development Machine (Now)

- `batch_process_adib.py` uses `OFFLINE_CONFIG`
- `OFFLINE_CONFIG.model_dir` points to `./models/official_models/`
- But **Paddle still finds your user cache** at `C:\Users\ziada\.paddlex\` and uses that
- This is **OK for testing** — the bundled models are there as backup

### On Bank PC (No Internet, RTX 5090)

- **Only** `./models/official_models/` exists (no user cache)
- Paddle is forced to use bundled models
- **No internet access needed**
- GPU support enabled by setting `device='gpu:0'`

## Key Files

### `offline_config.py` — Offline Configuration

- `model_dir`: Points to bundled `./models/official_models/`
- `device`: CPU for development, GPU ('gpu:0') for bank PC
- Pre-configured with all required settings

### `batch_process_adib.py` — Entry Script

- Now imports `OFFLINE_CONFIG`
- Uses bundled models path by default
- Can override device at runtime if needed

### `models/official_models/` — Bundled Models

- All 6 required PaddleOCR models
- Ready to deploy to bank PC (no downloads needed)

## Test on Your Machine

Run (should use bundled models if `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`):

```powershell
python batch_process_adib.py
```

Check logs for:

- `✓ Model loaded for ar`
- `✓ Model loaded for en`

## Deploy to Bank PC

### 1. Copy Files

```
Copy entire project folder to bank PC
(includes models/official_models/)
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
pip install paddle-gpu  # RTX 5090 support
```

### 3. Enable GPU Mode

Edit `offline_config.py` or create override:

```python
OFFLINE_CONFIG.device = 'gpu:0'  # RTX 5090
```

### 4. Set Offline Flags (PowerShell)

```powershell
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = "True"
```

### 5. Run

```powershell
python batch_process_adib.py
```

## Troubleshooting

### Models loading from wrong location?

- This is normal on dev machine (uses cached models)
- On bank PC with no cache, it will use bundled models
- If you want to FORCE bundled models locally, delete:
  ```powershell
  Remove-Item -Path $env:USERPROFILE\.paddlex -Recurse -Force
  ```

### GPU not detected?

- Verify NVIDIA driver installed
- Verify CUDA + cuDNN installed
- Verify `paddle-gpu` installed (not `paddle`)
- Test: `python -c "import paddle; print(paddle.device.get_device())"`

### Model files not found on bank PC?

- Confirm `models/official_models/` copied to bank PC
- Confirm `OFFLINE_CONFIG.model_dir` points to it
- Confirm `model_dir` is absolute or relative to script location
