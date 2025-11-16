# crack_server.py
import io
import base64
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO
from flask import Flask, request, jsonify
from flask_cors import CORS
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops

app = Flask(__name__)
CORS(app)

# === CONFIG ===
# Try to use a custom model if present; otherwise fall back to an official tiny seg model.
# If you have a trained model, set MODEL_PATH = "path/to/your_crack_model.pt"
MODEL_PATH = "yolov8n-seg.pt"   # ultralytics will download if not present
# Severity thresholds (in millimeters if pixels_per_mm provided, otherwise in pixels)
SEVERITY_THRESHOLDS = {
    "minor": 5,       # <= 5 mm (or px if no scale)
    "medium": 20,     # <= 20 mm
    "severe": 50,     # <= 50 mm
    # > severe => critical
}

# Load model (this may download weights if needed)
print("Loading model:", MODEL_PATH)
model = YOLO(MODEL_PATH)

def b64_from_image(img_bgr, fmt="png"):
    """Return data URL base64 string for a BGR OpenCV image"""
    _, buffer = cv2.imencode(f".{fmt}", img_bgr)
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/{fmt};base64,{b64}"

def read_b64_image(data_url):
    """Accept data:image/...;base64,... and return BGR numpy image"""
    header, encoded = data_url.split(",", 1) if "," in data_url else ("", data_url)
    b = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(b)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def compute_crack_metrics(binary_mask, pixels_per_mm=None):
    """
    binary_mask: np.uint8 mask (0/255) single channel
    Returns: dict with area_px, length_px, length_mm(if scale), bbox, centroid
    """
    # ensure binary {0,1}
    mask01 = (binary_mask > 0).astype(np.uint8)
    area_px = int(mask01.sum())

    # skeletonize - works on boolean array with shape (H, W)
    sk = skeletonize(mask01.astype(bool))
    length_px = float(sk.sum())  # approximate pixel-length of skeleton

    # connected components to get bbox and centroid of largest component
    labeled = label(mask01)
    props = regionprops(labeled)
    if len(props) == 0:
        bbox = None
        centroid = None
        largest_area = 0
    else:
        # choose largest region
        largest = max(props, key=lambda p: p.area)
        minr, minc, maxr, maxc = largest.bbox
        bbox = [int(minc), int(minr), int(maxc), int(maxr)]  # [x1,y1,x2,y2]
        centroid = [float(largest.centroid[1]), float(largest.centroid[0])]
        largest_area = int(largest.area)

    length_mm = None
    if pixels_per_mm:
        try:
            length_mm = length_px / float(pixels_per_mm)
        except Exception:
            length_mm = None

    return {
        "area_px": int(area_px),
        "largest_region_px": int(largest_area),
        "length_px": float(length_px),
        "length_mm": float(length_mm) if length_mm is not None else None,
        "bbox": bbox,
        "centroid": centroid
    }

def severity_from_length(length_val, pixels_per_mm=None):
    """
    length_val: if pixels_per_mm provided compute thresholds in mm; otherwise thresholds are in px
    Returns severity string.
    """
    if pixels_per_mm:
        # thresholds are in mm as configured
        if length_val <= SEVERITY_THRESHOLDS["minor"]:
            return "Minor"
        if length_val <= SEVERITY_THRESHOLDS["medium"]:
            return "Medium"
        if length_val <= SEVERITY_THRESHOLDS["severe"]:
            return "Severe"
        return "Critical"
    else:
        # If length_val is px, we still apply thresholds but user should preferably send pixels_per_mm
        if length_val <= SEVERITY_THRESHOLDS["minor"]:
            return "Minor"
        if length_val <= SEVERITY_THRESHOLDS["medium"]:
            return "Medium"
        if length_val <= SEVERITY_THRESHOLDS["severe"]:
            return "Severe"
        return "Critical"

@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Expects JSON:
    {
      "image": "data:image/png;base64,...",
      "pixels_per_mm": optional float (to convert px->mm)
    }
    Returns JSON with:
      - mask (base64), overlayed image (b64), boxes [{x1,y1,x2,y2,score}], confidence (max score),
        area_px, length_px, length_mm (if scale), severity
    """
    payload = request.get_json(force=True)
    img_b64 = payload.get("image")
    pixels_per_mm = payload.get("pixels_per_mm", None)

    if img_b64 is None:
        return jsonify({"error": "No image provided"}), 400

    try:
        img_bgr = read_b64_image(img_b64)
    except Exception as e:
        return jsonify({"error": f"Error decoding image: {str(e)}"}), 400

    # Run model (single image)
    results = model.predict(img_bgr, imgsz=1024, conf=0.25, verbose=False)  # return set

    if len(results) == 0:
        return jsonify({"error": "No results from model"}), 500

    res = results[0]

    # masks: res.masks.data is tensor [N, H_mask, W_mask] or res.masks.data per instance
    masks = []
    boxes = []
    scores = []

    # Some versions of ultralytics store masks differently; handle both
    # Attempt to extract instance masks
    try:
        # res.masks.data -> NumPy (N, H, W)
        mask_tensors = res.masks.data.cpu().numpy()  # shape (N, H, W)
        for i in range(mask_tensors.shape[0]):
            m = (mask_tensors[i] * 255).astype(np.uint8)
            masks.append(m)
    except Exception:
        # fallback: res.masks.xy or res.masks.data may be absent; try res.boxes
        if hasattr(res, "masks") and res.masks is not None:
            try:
                for mask_obj in res.masks:
                    m = (mask_obj.cpu().numpy() * 255).astype(np.uint8)
                    masks.append(m)
            except Exception:
                masks = []
        else:
            masks = []

    # boxes and scores from res.boxes
    if hasattr(res, "boxes"):
        for box in res.boxes:
            # each box usually has xyxy, conf
            try:
                xyxy = box.xyxy.cpu().numpy().tolist()[0]
                conf = float(box.conf.cpu().numpy()[0]) if hasattr(box, "conf") else float(box.conf)
                boxes.append([float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])])
                scores.append(conf)
            except Exception:
                # fallback structure
                try:
                    arr = box.xyxy.numpy()
                    boxes.append(arr.tolist())
                except:
                    pass

    # If masks missing but boxes present, create mask from boxes (coarse)
    if len(masks) == 0 and len(boxes) > 0:
        h, w = img_bgr.shape[:2]
        for bx in boxes:
            x1, y1, x2, y2 = map(int, bx)
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(m, (x1, y1), (x2, y2), 255, -1)
            masks.append(m)

    # Merge instance masks into a single combined mask
    if len(masks) > 0:
        combined = np.zeros_like(masks[0], dtype=np.uint8)
        for m in masks:
            combined = cv2.bitwise_or(combined, (m>127).astype(np.uint8)*255)
    else:
        combined = np.zeros(img_bgr.shape[:2], dtype=np.uint8)

    # Compute metrics
    metrics = compute_crack_metrics(combined, pixels_per_mm=pixels_per_mm)
    # Choose max score as confidence
    confidence = max(scores) if len(scores) > 0 else 0.0
    # If pixels_per_mm provided, use length_mm for severity else use length_px
    length_for_severity = metrics["length_mm"] if metrics["length_mm"] is not None else metrics["length_px"]
    severity = severity_from_length(length_for_severity, pixels_per_mm=bool(pixels_per_mm))

    # Create overlay image (original + colored mask)
    overlay = img_bgr.copy()
    if combined.sum() > 0:
        color_mask = np.zeros_like(img_bgr)
        color_mask[..., 2] = (combined > 0).astype(np.uint8) * 150  # red-ish overlay
        overlay = cv2.addWeighted(overlay, 0.8, color_mask, 0.6, 0)

    # encode outputs to base64
    mask_b64 = b64_from_image(combined, fmt="png")
    overlay_b64 = b64_from_image(overlay, fmt="jpg")
    orig_b64 = b64_from_image(img_bgr, fmt="jpg")

    # Prepare box list with ints
    boxes_out = [{"x1": int(b[0]), "y1": int(b[1]), "x2": int(b[2]), "y2": int(b[3]), "score": float(scores[i]) if i < len(scores) else None}
                 for i, b in enumerate(boxes)]

    return jsonify({
        "mask": mask_b64,
        "overlay": overlay_b64,
        "original": orig_b64,
        "boxes": boxes_out,
        "confidence": float(confidence),
        "metrics": metrics,
        "severity": severity
    })

if __name__ == "__main__":
    print("Starting crack segmentation server on port 5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
