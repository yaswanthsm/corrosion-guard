# Corrosion Detection and Monitoring System

Flask backend + single-page UI. Pipeline from your PPT: upload image, OpenCV resize and denoise,
YOLO11n detection, U-Net mask, coverage %, Low/Medium/High risk, previous vs current comparison,
Linear Regression forecast, maintenance advice.

## Run in VS Code
1. Open this folder in VS Code (File > Open Folder).
2. Terminal > New Terminal, then:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:5000. Select the `.venv` interpreter in VS Code (Ctrl+Shift+P > Python: Select Interpreter).

## Models (in `models/`)
- `yolo11n_corrosion.pt`: Ultralytics YOLO11n, class `corrosion`, trained at 640. This checkpoint is from **epoch 15 of 100** (mAP50 0.56), so detections will improve if you train longer and replace the file with your `best.pt`.
- `unet_corrosion.pt`: plain state-dict, rebuilt in `unet.py` from its layer shapes. The file does not store input size, normalisation or skip-concat order, so check your Colab and set these if the mask looks wrong:
  `UNET_SIZE` (default 256), `UNET_THR` (0.5), `UNET_CAT` (`x_skip` or `skip_x`).
  Example (PowerShell): `$env:UNET_SIZE=512; $env:UNET_CAT="skip_x"; python app.py`
  If you normalised with ImageNet mean/std in Colab, add that in `unet_mask()` in `app.py`.

## Rules you can change (top of `app.py`)
- Risk: coverage < 12% Low, 12-30% Medium, >= 30% High (`LOW`, `HIGH`).
- Coverage: "Auto" uses the U-Net mask; "YOLO boxes" uses the union of box areas, as in your slides.
- Forecast: needs 3+ inspections of the same asset name; predicts the next 3.
- "Load sample history" inserts the 6/10/14/18% demo values and is labelled as sample data.

History is stored in `data/inspections.db`; annotated images in `data/img/`.
