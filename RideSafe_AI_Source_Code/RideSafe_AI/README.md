# RideSafe AI — source-code prototype

## What is included
- Flask web dashboard
- Image upload and YOLOv8 inference route
- Laptop webcam streaming route
- Detection summary with helmet / no-helmet counts
- Training script and dataset YAML example
- Responsive HTML/CSS interface

## Important: model and dataset are not included
You selected that you currently have no dataset or trained model. Therefore, this package contains the complete application and training code, but it cannot perform genuine helmet classification until you obtain and prepare a correctly labelled dataset, train the model, and place the resulting weights at `models/best.pt`.

A generic `yolov8n.pt` model is only a starting object-detection model. It is not automatically a helmet/no-helmet classifier.

## Expected dataset labels
The example assumes two classes:
- `0: helmet`
- `1: no_helmet`

Create a YOLO-format dataset with images and matching `.txt` label files. Each label line should use:
`class_id x_center y_center width height`
Coordinates must be normalized between 0 and 1.

Recommended folder layout:
```
your_helmet_dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Copy `dataset/helmet.yaml.example` to `dataset/helmet.yaml`, then edit `path` to point to your dataset.

## Setup (when you are ready to run it)
1. Install Python 3.10 or 3.11.
2. Create and activate a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`
4. Prepare the dataset and edit `dataset/helmet.yaml`.
5. Run training: `python train.py`
6. Copy `runs/helmet/ridesafe_yolov8/weights/best.pt` to `models/best.pt`.
7. Start the web app: `python app.py`
8. Open `http://127.0.0.1:5000` in a browser and allow camera access if prompted.

## Notes
- Webcam index is currently `0` in `app.py`; change it if your camera uses another index.
- This is a local academic prototype. The Flask development server is not production-ready.
- The webcam stream uses OpenCV and may need camera permissions or a local desktop session.
- Detection performance depends on dataset quality, camera position, lighting, distance, occlusion and validation.
- This is not an automated fine or legal enforcement system. Human review is required for consequential decisions.
- If the dataset uses different class names, update `CLASS_ALIASES` in `detect.py`.
