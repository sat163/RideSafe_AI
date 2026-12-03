"""
Run this only after preparing and labeling a helmet-detection dataset.
Dataset YAML format is shown in dataset/helmet.yaml.example.
"""
from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")  # downloads the YOLOv8 nano base model if needed
    model.train(
        data="dataset/helmet.yaml",
        epochs=60,
        imgsz=640,
        batch=8,
        project="runs/helmet",
        name="ridesafe_yolov8"
    )
    # After training, copy:
    # runs/helmet/ridesafe_yolov8/weights/best.pt
    # into models/best.pt

if __name__ == "__main__":
    main()
