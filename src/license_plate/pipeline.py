from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import time
import cv2

from src.common.model_registry import load_model_registry, require_model_path
from src.license_plate.detector import VehicleDetector, PlateRecognizer, CarBrandClassifier
from src.license_plate.visualizer import LPRVisualizer


@dataclass(frozen=True)
class LicensePlatePipelineConfig:
    vehicle_model_path: Optional[str] = None
    plate_model_path: Optional[str] = None
    brand_model_path: Optional[str] = None
    registry_path: Optional[str] = None
    vehicle_conf: float = 0.40
    plate_conf: float = 0.35
    brand_conf: float = 0.35
    imgsz: int = 640
    target_classes: tuple = ("car", "motorcycle", "bus", "truck")
    show_window: bool = True
    save_output: bool = True
    output_path: str = "output/annotated.mp4"


class LicensePlatePipeline:
    """Vehicle detection, optional plate localization/OCR, brand classification and HUD."""
    def __init__(self, config=None):
        self.config = config or LicensePlatePipelineConfig()
        registry = load_model_registry(self.config.registry_path)
        vehicle_path = require_model_path(self.config.vehicle_model_path, registry, "vehicle_detector")
        plate_path = require_model_path(self.config.plate_model_path, registry, "plate_detector")
        brand_path = require_model_path(self.config.brand_model_path, registry, "brand_classifier")
        self.vehicle_detector = VehicleDetector(vehicle_path, self.config.vehicle_conf, self.config.imgsz)
        self.plate_recognizer = PlateRecognizer(plate_path, self.config.plate_conf)
        self.brand_classifier = CarBrandClassifier(brand_path, self.config.brand_conf)
        self.visualizer = LPRVisualizer()
        self.track_history = {}
        self.next_track_id = 1
        self.frame_index = 0

    def _assign_track_id(self, box):
        # Lightweight centroid association suitable for a demo; use ByteTrack/DeepSORT for production.
        x1, y1, x2, y2 = box
        cx, cy = (x1+x2)/2, (y1+y2)/2
        best_id, best_dist = None, 1e9
        for track_id, old in self.track_history.items():
            ox, oy = old["centroid"]
            dist = ((cx-ox)**2 + (cy-oy)**2) ** 0.5
            if dist < best_dist:
                best_id, best_dist = track_id, dist
        if best_id is not None and best_dist < 90:
            self.track_history[best_id]["centroid"] = (cx, cy)
            self.track_history[best_id]["last_seen"] = self.frame_index
            return best_id
        track_id = self.next_track_id
        self.next_track_id += 1
        self.track_history[track_id] = {"centroid": (cx, cy), "last_seen": self.frame_index}
        return track_id

    def process_frame(self, frame):
        started = time.perf_counter()
        detections = self.vehicle_detector.detect(frame)
        results = []
        h, w = frame.shape[:2]
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = frame[y1:y2, x1:x2]
            brand = self.brand_classifier.classify(crop)
            plate_text, plate_boxes = "", []
            for px1, py1, px2, py2, pconf in self.plate_recognizer.detect(crop):
                px1, py1, px2, py2 = max(0,px1), max(0,py1), min(crop.shape[1],px2), min(crop.shape[0],py2)
                plate_crop = crop[py1:py2, px1:px2]
                text = self.plate_recognizer.read_text(plate_crop)
                if text and not plate_text:
                    plate_text = text
                plate_boxes.append((x1+px1, y1+py1, x1+px2, y1+py2))
            results.append({
                "track_id": self._assign_track_id((x1,y1,x2,y2)),
                "box": (x1,y1,x2,y2),
                "vehicle_type": det["label"],
                "vehicle_conf": det["confidence"],
                "brand": brand["brand"],
                "brand_conf": brand["confidence"],
                "plate_text": plate_text,
                "plate_boxes": plate_boxes
            })
        self.frame_index += 1
        elapsed = max(time.perf_counter()-started, 1e-6)
        return results, 1.0/elapsed

    def run(self, source=0):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = None
        if self.config.save_output:
            out = Path(self.config.output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                vehicles, measured_fps = self.process_frame(frame)
                rendered = self.visualizer.draw(frame, vehicles, measured_fps)
                if writer:
                    writer.write(rendered)
                if self.config.show_window:
                    cv2.imshow("License Plate & Vehicle Brand Recognition", rendered)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
