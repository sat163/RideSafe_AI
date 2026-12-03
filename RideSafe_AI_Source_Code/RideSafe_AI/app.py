from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, Response, flash
from werkzeug.utils import secure_filename
from detect import HelmetDetector
import cv2
import time

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
RESULT_DIR = BASE_DIR / "static" / "results"
MODEL_PATH = BASE_DIR / "models" / "best.pt"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

app = Flask(__name__)
app.secret_key = "change-this-development-secret"
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

detector = HelmetDetector(MODEL_PATH)
camera = None

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def index():
    return render_template("index.html", model_ready=detector.ready)

@app.route("/detect", methods=["POST"])
def detect_image():
    if "image" not in request.files:
        flash("Please choose an image first.")
        return redirect(url_for("index"))
    file = request.files["image"]
    if not file.filename or not allowed_file(file.filename):
        flash("Upload a JPG, JPEG, PNG, BMP or WEBP image.")
        return redirect(url_for("index"))

    safe_name = secure_filename(file.filename)
    stamp = str(int(time.time() * 1000))
    input_name = f"{stamp}_{safe_name}"
    input_path = UPLOAD_DIR / input_name
    output_name = f"detected_{input_name.rsplit('.', 1)[0]}.jpg"
    output_path = RESULT_DIR / output_name
    file.save(input_path)

    try:
        summary = detector.predict_image(input_path, output_path)
    except RuntimeError as exc:
        flash(str(exc))
        return redirect(url_for("index"))

    return render_template(
        "result.html",
        input_url=url_for("static", filename=f"uploads/{input_name}"),
        output_url=url_for("static", filename=f"results/{output_name}"),
        summary=summary,
        model_ready=detector.ready
    )

def camera_frames():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        return
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        try:
            frame, _ = detector.annotate_frame(frame)
        except RuntimeError:
            pass
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

@app.route("/camera")
def camera_page():
    return render_template("camera.html", model_ready=detector.ready)

@app.route("/video_feed")
def video_feed():
    return Response(camera_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stop_camera")
def stop_camera():
    global camera
    if camera is not None:
        camera.release()
        camera = None
    return redirect(url_for("index"))

@app.route("/about")
def about():
    return render_template("about.html", model_ready=detector.ready)

if __name__ == "__main__":
    # Development server only. Do not expose it directly to the public internet.
    app.run(host="127.0.0.1", port=5000, debug=True)
