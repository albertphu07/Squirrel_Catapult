from flask import Flask, render_template, Response
from ultralytics import YOLO
import cv2

app = Flask(__name__)

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open Camera")

def generated_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model (frame)
        annotated_frame = results[0].plot()

        ret, buffer = cv2.imencode('.jpeg', annotated_frame)
        frame_bytes = buffer.tobytes ()

        yield (b'--frame\r\n'
               b'Content-Type: image/jepg\r\n\r\n' + frame_bytes +
b'\r\n')
        


@app.route("/video")
def video_feed():
    return Response(generated_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/reload")
def reload():
    return "Reloading..."

@app.route("/fire")
def fire():
    return "Fired"

@app.route("/estop")
def stop():
    return "stop"

if __name__ == "__main__":
    app.run(debug=True)