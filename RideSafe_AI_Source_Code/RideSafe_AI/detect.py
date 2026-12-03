from pathlib import Path
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

class HelmetDetector:
    """
    Expects a custom YOLO model trained with two classes:
      0: helmet
      1: no_helmet
    Class names can be changed in CLASS_ALIASES below to match your dataset.
    """
    CLASS_ALIASES = {
        "helmet": "Helmet",
        "with_helmet": "Helmet",
        "no_helmet": "No Helmet",
        "without_helmet": "No Helmet",
        "no-helmet": "No Helmet",
    }

    def __init__(self, model_path, confidence=0.40):
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.model = None
        if YOLO is not None and self.model_path.exists():
            self.model = YOLO(str(self.model_path))

    @property
    def ready(self):
        return self.model is not None

    def _require_model(self):
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics is not installed. Install requirements.txt first."
            )
        if self.model is None:
            raise RuntimeError(
                "Trained model not found. Add your custom weights at models/best.pt. "
                "See README.md for dataset training instructions."
            )

    def _label(self, class_id):
        names = self.model.names
        raw_name = str(names.get(class_id, class_id)).lower().replace(" ", "_")
        return self.CLASS_ALIASES.get(raw_name, str(names.get(class_id, raw_name)))

    def _summarize(self, result):
        counts = {"Helmet": 0, "No Helmet": 0, "Other": 0}
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                label = self._label(class_id)
                if label not in counts:
                    counts["Other"] += 1
                else:
                    counts[label] += 1
                detections.append({
                    "label": label,
                    "confidence": round(confidence * 100, 1)
                })
        return {
            "total": len(detections),
            "helmet": counts["Helmet"],
            "no_helmet": counts["No Helmet"],
            "detections": detections
        }

    def predict_image(self, input_path, output_path):
        self._require_model()
        results = self.model.predict(
            source=str(input_path), conf=self.confidence, verbose=False
        )
        result = results[0]
        annotated = result.plot()
        cv2.imwrite(str(output_path), annotated)
        return self._summarize(result)

    def annotate_frame(self, frame):
        self._require_model()
        result = self.model.predict(
            source=frame, conf=self.confidence, verbose=False
        )[0]
        return result.plot(), self._summarize(result)
