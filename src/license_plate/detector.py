"""Detection, OCR and optional vehicle-brand classification adapters."""
from pathlib import Path
import re
import cv2

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import pytesseract
except Exception:
    pytesseract = None


class VehicleDetector:
    COCO_VEHICLES = {"car", "motorcycle", "bus", "truck"}

    def __init__(self, model_path=None, conf=0.40, imgsz=640):
        if YOLO is None:
            raise RuntimeError("Ultralytics is missing. Run: pip install -r requirements.txt")
        # Default COCO model downloads automatically on first run if not present.
        self.model = YOLO(str(model_path) if model_path else "yolov8n.pt")
        self.conf, self.imgsz = conf, imgsz

    def detect(self, frame):
        result = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        detections = []
        names = result.names
        if result.boxes is None:
            return detections
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id))
            if label not in self.COCO_VEHICLES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "box": (x1, y1, x2, y2),
                "label": label,
                "confidence": float(box.conf[0])
            })
        return detections


class PlateRecognizer:
    """Uses a custom YOLO plate detector when supplied; OCR uses Tesseract."""
    def __init__(self, model_path=None, conf=0.35):
        self.conf = conf
        self.model = None
        if model_path:
            if YOLO is None:
                raise RuntimeError("Install ultralytics to load the plate model.")
            self.model = YOLO(str(model_path))

    def detect(self, vehicle_crop):
        if self.model is None or vehicle_crop.size == 0:
            return []
        result = self.model.predict(vehicle_crop, conf=self.conf, verbose=False)[0]
        out = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                out.append((x1, y1, x2, y2, float(box.conf[0])))
        return out

    @staticmethod
    def read_text(plate_image):
        if pytesseract is None:
            return ""
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY) if len(plate_image.shape) == 3 else plate_image
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        try:
            text = pytesseract.image_to_string(threshold, config=config)
        except Exception:
            return ""
        return re.sub(r"[^A-Z0-9]", "", text.upper()).strip()


class CarBrandClassifier:
    """Optional custom YOLO classifier/detector. No brand is guessed without weights."""
    def __init__(self, model_path=None, conf=0.35):
        self.model = None
        self.conf = conf
        if model_path:
            if YOLO is None:
                raise RuntimeError("Install ultralytics to load the brand model.")
            self.model = YOLO(str(model_path))

    def classify(self, vehicle_crop):
        if self.model is None or vehicle_crop.size == 0:
            return {"brand": "Unknown", "confidence": 0.0}
        result = self.model.predict(vehicle_crop, conf=self.conf, verbose=False)[0]
        if result.probs is not None:
            idx = int(result.probs.top1)
            return {"brand": result.names[idx], "confidence": float(result.probs.top1conf)}
        if result.boxes is not None and len(result.boxes):
            best = max(result.boxes, key=lambda b: float(b.conf[0]))
            idx = int(best.cls[0])
            return {"brand": result.names.get(idx, "Unknown"), "confidence": float(best.conf[0])}
        return {"brand": "Unknown", "confidence": 0.0}
