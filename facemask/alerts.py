"""Logging + simple alerting for violations (no mask / incorrect mask)."""
import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

VIOLATIONS = {"without_mask", "mask_incorrect"}


class AlertLogger:
    def __init__(self, log_dir="logs", cooldown=3.0, save_snapshots=False, beep=False,
                 webhook=None):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cooldown = cooldown
        self.save_snapshots = save_snapshots
        self.beep = beep
        self.webhook = webhook
        self._last = 0.0
        self._lock = threading.Lock()
        self.n_alerts = 0

        self.csv_path = self.dir / "detections.csv"
        new = not self.csv_path.exists()
        self._csv = open(self.csv_path, "a", newline="")
        self._writer = csv.writer(self._csv)
        if new:
            self._writer.writerow(["time", "label", "confidence", "x", "y", "w", "h"])
        # one JSON object per line, so appending never rewrites the file
        self.alerts_path = self.dir / "alerts.jsonl"

    def __call__(self, frame, dets):
        now = datetime.now().isoformat(timespec="seconds")
        for d in dets:
            self._writer.writerow([now, d.label, f"{d.confidence:.3f}", *d.bbox])
        self._csv.flush()

        bad = [d for d in dets if d.label in VIOLATIONS]
        if not bad:
            return False
        with self._lock:
            if time.time() - self._last < self.cooldown:
                return False
            self._last = time.time()
            self.n_alerts += 1

        event = {"time": now, "violations": [{"label": d.label, "confidence": round(d.confidence, 3),
                                              "bbox": d.bbox} for d in bad]}
        if self.save_snapshots:
            snap = self.dir / "snapshots" / f"{now.replace(':', '-')}.jpg"
            snap.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(snap), frame)
            event["snapshot"] = str(snap)
        with open(self.alerts_path, "a") as f:
            f.write(json.dumps(event) + "\n")
        if self.beep:
            print("\a", end="", flush=True)
        if self.webhook:
            threading.Thread(target=self._post, args=(event,), daemon=True).start()
        return True

    def _post(self, event):
        import urllib.request
        try:
            req = urllib.request.Request(self.webhook, json.dumps(event).encode(),
                                         {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=3)
        except OSError:
            pass  # alerting should never take the camera loop down

    def recent(self, n=100):
        if not self.alerts_path.exists():
            return []
        lines = self.alerts_path.read_text().splitlines()[-n:]
        return [json.loads(x) for x in lines]

    def close(self):
        self._csv.close()
