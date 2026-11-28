"""Flask dashboard + REST API.

    python app/server.py                 # webcam 0, http://127.0.0.1:5000
    python app/server.py --source rtsp://... --port 8000
    python app/server.py --no-camera     # API only (POST /api/detect)
"""
import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from facemask.alerts import AlertLogger  # noqa: E402
from facemask.config import CLASSES, DEFAULT_CLASSIFIER  # noqa: E402
from facemask.draw import draw  # noqa: E402
from facemask.pipeline import frame_stats  # noqa: E402

app = Flask(__name__, template_folder=str(ROOT / "templates"))


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.start = datetime.now()
        self.counts = {c: 0 for c in CLASSES + ("uncertain",)}
        self.fps = 0.0
        self.frame = None
        self.recent = []
        self.alerts_enabled = True
        self.camera = None

    def update(self, dets, fps, frame):
        with self.lock:
            for d in dets:
                self.counts[d.label] += 1
            self.recent = [{"label": d.label, "confidence": round(d.confidence, 3),
                            "bbox": d.bbox} for d in dets]
            self.fps = fps
            self.frame = frame

    def stats(self):
        with self.lock:
            c = dict(self.counts)
            decided = sum(c[k] for k in CLASSES)
            up = int((datetime.now() - self.start).total_seconds())
            return {
                **c,
                "alerts": alert_log.n_alerts if alert_log else 0,
                "total_detections": decided + c["uncertain"],
                "compliance_rate": round(100 * c["with_mask"] / decided, 2) if decided else None,
                "fps": round(self.fps, 1),
                "uptime": f"{up // 3600:02d}:{up % 3600 // 60:02d}:{up % 60:02d}",
                "alerts_enabled": self.alerts_enabled,
                "recent_detections": self.recent,
            }


state = State()
detector = None
alert_log = None


def camera_loop(source, stop):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"could not open video source {source!r}")
        return
    t_prev = time.time()
    fps = 0.0
    while not stop.is_set():
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        dets = detector(frame)
        if alert_log and state.alerts_enabled:
            alert_log(frame, dets)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        state.update(dets, fps, draw(frame, dets))
    cap.release()


def mjpeg():
    while True:
        frame = state.frame
        if frame is None:
            time.sleep(0.1)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        time.sleep(1 / 25)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/css/<path:f>")
def css(f):
    return send_from_directory(ROOT / "static", f)


@app.route("/js/<path:f>")
def js(f):
    return send_from_directory(ROOT / "static", f)


@app.route("/api/stream")
def stream():
    return Response(mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def status():
    return jsonify({"status": "ok", "camera": state.camera, "classes": list(CLASSES),
                    "uptime": state.stats()["uptime"]})


@app.route("/api/stats")
def stats():
    return jsonify(state.stats())


@app.route("/api/detect", methods=["POST"])
def detect():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "send the image as multipart field 'image'"}), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400
    dets = detector(img)
    return jsonify({"stats": frame_stats(dets), "detections": [d.to_dict() for d in dets]})


@app.route("/api/logs")
def logs():
    n = request.args.get("n", 100, type=int)
    return jsonify(alert_log.recent(n) if alert_log else [])


@app.route("/api/screenshot", methods=["POST"])
def screenshot():
    if state.frame is None:
        return jsonify({"error": "no frame yet"}), 404
    out = Path(alert_log.dir if alert_log else "logs") / "snapshots"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"manual_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    cv2.imwrite(str(path), state.frame)
    return jsonify({"saved": str(path)})


@app.route("/api/config", methods=["GET", "PUT"])
def config():
    if request.method == "PUT":
        data = request.get_json(silent=True) or {}
        if "alerts_enabled" in data:
            state.alerts_enabled = bool(data["alerts_enabled"])
        if "min_confidence" in data:
            detector.min_confidence = float(data["min_confidence"])
    return jsonify({"alerts_enabled": state.alerts_enabled,
                    "min_confidence": detector.min_confidence})


def main():
    global detector, alert_log
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--source", default="0", help="camera index, file or stream URL")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--model", default=str(DEFAULT_CLASSIFIER))
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    from facemask.models import quiet_tf
    quiet_tf()
    from facemask.pipeline import MaskDetector
    detector = MaskDetector(args.model)
    alert_log = AlertLogger(args.log_dir, save_snapshots=True)

    stop = threading.Event()
    if not args.no_camera:
        src = int(args.source) if args.source.isdigit() else args.source
        state.camera = args.source
        threading.Thread(target=camera_loop, args=(src, stop), daemon=True).start()
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        stop.set()
        alert_log.close()


if __name__ == "__main__":
    main()
