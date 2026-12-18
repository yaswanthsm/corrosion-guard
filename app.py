"""Corrosion Guard: Flask backend using the existing YOLO11n and U-Net weights."""
import os
import time
import uuid
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, request, jsonify, send_from_directory
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
IMG = ROOT / "data" / "img"
IMG.mkdir(parents=True, exist_ok=True)

CFG = {
    "yolo": os.getenv("YOLO_PATH", str(ROOT / "models" / "yolo11n_corrosion.pt")),
    "unet": os.getenv("UNET_PATH", str(ROOT / "models" / "unet_corrosion.pt")),
    "conf": float(os.getenv("CONF", "0.25")),
    "strict_conf": float(os.getenv("STRICT_CONF", "0.35")),
    "min_area": float(os.getenv("MIN_AREA", "0.001")),
    "size": int(os.getenv("UNET_SIZE", "256")),
    "thr": float(os.getenv("UNET_THR", "0.5")),
}

# These are screening bands, not engineering acceptance limits.
LOW, HIGH = 12.0, 30.0
ADVICE = {
    "Low": "Lower detected surface coverage. Continue scheduled inspections; this image alone cannot confirm structural condition.",
    "Medium": "Moderate detected coverage. Arrange a closer inspection and compare with previous images.",
    "High": "High detected coverage. Prioritise an engineering inspection, including coating condition and remaining metal thickness.",
}

app = Flask(__name__, static_folder="static", static_url_path="/static")
db = sqlite3.connect(ROOT / "data" / "inspections.db", check_same_thread=False)
db.row_factory = sqlite3.Row
db.execute(
    """CREATE TABLE IF NOT EXISTS insp(
       id TEXT PRIMARY KEY, asset TEXT, ts REAL, coverage REAL,
       cov_box REAL, cov_seg REAL, risk TEXT, n INTEGER, src TEXT,
       img TEXT, sample INTEGER DEFAULT 0)"""
)
db.commit()
_models = {}


def risk_of(coverage):
    if coverage < LOW:
        return "Low"
    if coverage < HIGH:
        return "Medium"
    return "High"


def rust_mask(img):
    """
    Conservative rust-colour gate.
    Beige/sand pixels usually have lower saturation and are rejected.
    This deliberately favours fewer false positives over counting every brownish pixel.
    It is still a heuristic, not a substitute for labelled corrosion segmentation.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # OpenCV hue range is 0..179. Keep stronger red/orange/brown chroma.
    warm_hue = (h <= 22) | (h >= 172)
    chromatic_rust = warm_hue & (s >= 85) & (v >= 25) & (v <= 210)

    # Reject pale beige/yellow sand and washed-out highlights.
    not_pale = (s >= 95) | (v <= 150)
    mask = (chromatic_rust & not_pale).astype(np.uint8)

    # Remove isolated colour noise without expanding regions across boundaries.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask.astype(bool)


def yolo_model():
    if "yolo" not in _models:
        from ultralytics import YOLO
        if not Path(CFG["yolo"]).exists():
            raise FileNotFoundError(
                f"YOLO weights not found: {CFG['yolo']}. Put yolo11n_corrosion.pt in the models folder."
            )
        _models["yolo"] = YOLO(CFG["yolo"])
    return _models["yolo"]


def unet_model():
    if "unet" not in _models:
        from unet import UNet
        weight_path = Path(CFG["unet"])
        if not weight_path.exists():
            raise FileNotFoundError(
                f"U-Net weights not found: {weight_path}. Put unet_corrosion.pt in the models folder."
            )

        # The supplied training notebook defines UNet with a default channel
        # configuration, so instantiate it without passing the old "x_skip" string.
        net = UNet()
        try:
            checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(weight_path, map_location="cpu")

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        # Support checkpoints saved from DataParallel.
        if isinstance(checkpoint, dict) and any(k.startswith("module.") for k in checkpoint):
            checkpoint = {k.replace("module.", "", 1): v for k, v in checkpoint.items()}

        net.load_state_dict(checkpoint, strict=True)
        _models["unet"] = net.eval()
    return _models["unet"]


def unet_mask(img):
    net = unet_model()
    size = CFG["size"]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        output = net(x)
        # Handle models that return a tuple/list or a single-channel tensor.
        if isinstance(output, (tuple, list)):
            output = output[0]
        probabilities = torch.sigmoid(output)[0, 0].cpu().numpy()
    probabilities = cv2.resize(
        probabilities, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR
    )
    return probabilities >= CFG["thr"]


def rows(asset):
    return [
        dict(r)
        for r in db.execute("SELECT * FROM insp WHERE asset=? ORDER BY ts", (asset,))
    ]


def forecast(records):
    if len(records) < 3:
        return {"ready": False, "needed": 3 - len(records)}
    n = len(records)
    x = np.arange(1, n + 1).reshape(-1, 1)
    y = np.array([r["coverage"] for r in records], dtype=float)
    lr = LinearRegression().fit(x, y)
    future_x = np.arange(n + 1, n + 4)
    predicted = np.clip(lr.predict(future_x.reshape(-1, 1)), 0, 100)
    slope = float(lr.coef_[0])
    to_high = None if slope < 0.05 else max(0.0, (HIGH - lr.intercept_) / slope - n)
    return {
        "ready": True,
        "slope": round(slope, 2),
        "r2": round(float(lr.score(x, y)), 3),
        "predicted": [
            {"n": int(i), "coverage": round(float(v), 1)}
            for i, v in zip(future_x, predicted)
        ],
        "to_high": None if to_high is None else round(to_high, 1),
    }


def state(asset):
    history = rows(asset)
    for record in history:
        record["img"] = f"/data/img/{record['img']}" if record["img"] else None
    return {
        "history": history,
        "forecast": forecast(history),
        "thresholds": {"low": LOW, "high": HIGH},
    }


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/data/img/<path:filename>")
def img_file(filename):
    return send_from_directory(IMG, filename)


@app.get("/api/state")
def api_state():
    return jsonify(state(request.args.get("asset", "Hull section A")))


@app.post("/api/analyze")
def analyze():
    uploaded = request.files.get("image")
    if uploaded is None:
        return jsonify(error="Choose a JPG or PNG inspection image."), 400

    raw = np.frombuffer(uploaded.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="The uploaded file could not be read as an image."), 400

    asset = (request.form.get("asset") or "Hull section A").strip() or "Hull section A"
    requested_source = request.form.get("source", "auto").lower()
    strict = request.form.get("filter", "strict") == "strict"

    scale = min(1.0, 1280 / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    img = cv2.bilateralFilter(img, 5, 40, 40)

    height, width = img.shape[:2]
    notes = []
    candidates = []
    raw_seg = None
    yolo_ok = False

    # Run both existing models independently. A failure in one should not
    # prevent the other from providing a result.
    try:
        result = yolo_model().predict(
            img, imgsz=640, conf=CFG["conf"], verbose=False
        )[0]
        yolo_ok = True
        if result.boxes is not None:
            for coords, confidence in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist()
            ):
                x1, y1, x2, y2 = map(int, coords)
                x1, x2 = max(0, x1), min(width, x2)
                y1, y2 = max(0, y1), min(height, y2)
                if x2 > x1 and y2 > y1:
                    candidates.append(
                        {"box": [x1, y1, x2, y2], "conf": float(confidence)}
                    )
    except Exception as exc:
        notes.append(f"YOLO11n unavailable: {exc}")

    try:
        raw_seg = unet_mask(img)
    except Exception as exc:
        notes.append(f"U-Net unavailable: {exc}")

    if not yolo_ok and raw_seg is None:
        return jsonify(error="Neither model could complete analysis.", notes=notes), 503

    rust = rust_mask(img)
    accepted_boxes = []
    ignored_boxes = []
    roi = np.zeros((height, width), dtype=bool)

    for candidate in candidates:
        x1, y1, x2, y2 = candidate["box"]
        box_area = (x2 - x1) * (y2 - y1)
        if box_area <= 0 or box_area / (height * width) < CFG["min_area"]:
            ignored_boxes.append(candidate)
            continue

        region = np.s_[y1:y2, x1:x2]
        rust_fraction = float(rust[region].mean())
        seg_fraction = float(raw_seg[region].mean()) if raw_seg is not None else 0.0
        candidate["conf"] = round(candidate["conf"], 3)
        candidate["rust"] = round(rust_fraction, 3)
        candidate["segmentation"] = round(seg_fraction, 3)

        confidence_ok = candidate["conf"] >= (
            CFG["strict_conf"] if strict else CFG["conf"]
        )
        # Accept a box if either the broader rust candidate mask OR the
        # segmentation model supports it. This avoids rejecting weathered rust
        # merely because its colour is not bright orange.
        visual_support = rust_fraction >= 0.05 or seg_fraction >= 0.05
        if confidence_ok and visual_support:
            accepted_boxes.append(candidate)
            roi[region] = True
        else:
            ignored_boxes.append(candidate)

    box_mask = roi
    cov_box = float(box_mask.mean() * 100) if yolo_ok else None
    cov_seg = float(raw_seg.mean() * 100) if raw_seg is not None else None

    # IMPORTANT: never OR the raw U-Net mask with colour candidates.
    # The raw U-Net mask may reproduce the notebook's colour-generated pseudo-labels
    # and can therefore include sand/beige surfaces. Require both U-Net support
    # AND the conservative rust-colour gate in the default/strict path.
    colour_in_regions = rust & roi
    gated_unet = (raw_seg & rust) if raw_seg is not None else None

    if requested_source == "boxes":
        selected_mask = colour_in_regions
        used_source = "YOLO regions + conservative rust pixels"
    elif raw_seg is not None:
        selected_mask = gated_unet
        used_source = "U-Net AND conservative rust-colour gate"
        # If YOLO regions exist, keep the gated U-Net pixels only where a
        # YOLO region supports them. This reduces unrelated background hits.
        if yolo_ok and np.any(roi):
            selected_mask = selected_mask & roi
            used_source += " AND YOLO regions"
    elif np.any(roi):
        selected_mask = colour_in_regions
        used_source = "YOLO regions + conservative rust pixels"
    else:
        return jsonify(error="Models ran, but no usable corrosion regions were found.", notes=notes), 422

    if not np.any(selected_mask):
        notes.append(
            "No pixels passed the conservative rust filter. This may be a false negative; "
            "inspect the image and do not interpret zero coverage as proof of no corrosion."
        )

    coverage = round(float(selected_mask.mean() * 100), 1)
    cov_colour = round(float(colour_in_regions.mean() * 100), 1)
    risk = risk_of(coverage)

    # Render the selected pixel mask and accepted/rejected YOLO regions.
    output = img.copy()
    overlay = output.copy()
    overlay[selected_mask] = (28, 86, 212)  # blue overlay for measured pixels
    output = cv2.addWeighted(overlay, 0.42, output, 0.58, 0)

    for box in ignored_boxes:
        x1, y1, x2, y2 = box["box"]
        cv2.rectangle(output, (x1, y1), (x2, y2), (130, 130, 130), 1)
    for box in accepted_boxes:
        x1, y1, x2, y2 = box["box"]
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 176, 255), 2)
        cv2.putText(
            output, f"corrosion {box['conf']:.2f}",
            (x1 + 4, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 176, 255), 2
        )

    inspection_id = uuid.uuid4().hex[:10]
    image_name = f"{inspection_id}.jpg"
    cv2.imwrite(
        str(IMG / image_name), output,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )

    previous = next((r for r in reversed(rows(asset)) if r["img"]), None)
    db.execute(
        "INSERT INTO insp VALUES(?,?,?,?,?,?,?,?,?,?,0)",
        (
            inspection_id, asset, time.time(), coverage, cov_box, cov_seg,
            risk, len(accepted_boxes), used_source, image_name
        ),
    )
    db.commit()

    return jsonify(
        id=inspection_id,
        coverage=coverage,
        risk=risk,
        source=used_source,
        cov_box=round(cov_box, 1) if cov_box is not None else None,
        cov_seg=round(cov_seg, 1) if cov_seg is not None else None,
        cov_colour=cov_colour,
        cov_gated_unet=round(float(gated_unet.mean() * 100), 1) if gated_unet is not None else None,
        boxes=accepted_boxes,
        ignored=len(ignored_boxes),
        strict=strict,
        image=f"/data/img/{image_name}",
        advice=ADVICE[risk],
        notes=notes,
        previous=(
            {"image": f"/data/img/{previous['img']}", "coverage": previous["coverage"]}
            if previous else None
        ),
        **state(asset),
    )


@app.post("/api/sample")
def sample():
    payload = request.get_json(silent=True) or {}
    asset = (payload.get("asset") or "Hull section A").strip()
    timestamp = time.time() - 4 * 86400
    for index, coverage in enumerate([6, 10, 14, 18]):
        db.execute(
            "INSERT INTO insp VALUES(?,?,?,?,?,?,?,?,?,?,1)",
            (
                uuid.uuid4().hex[:10], asset, timestamp + index, coverage,
                None, None, risk_of(coverage), 0, "sample", None
            ),
        )
    db.commit()
    return jsonify(state(asset))


@app.delete("/api/history")
def clear():
    asset = request.args.get("asset", "Hull section A")
    db.execute("DELETE FROM insp WHERE asset=?", (asset,))
    db.commit()
    return jsonify(state(asset))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
