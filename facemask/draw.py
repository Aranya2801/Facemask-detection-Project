import cv2

COLORS = {  # BGR
    "with_mask": (60, 180, 75),
    "without_mask": (40, 40, 220),
    "mask_incorrect": (0, 170, 255),
    "uncertain": (160, 160, 160),
}
TEXT = {"with_mask": "mask", "without_mask": "no mask",
        "mask_incorrect": "incorrect", "uncertain": "?"}


def draw(frame, dets, show_conf=True):
    for d in dets:
        x, y, w, h = d.bbox
        c = COLORS.get(d.label, (200, 200, 200))
        t = TEXT.get(d.label, d.label) + (f" {d.confidence:.2f}" if show_conf else "")
        cv2.rectangle(frame, (x, y), (x + w, y + h), c, 2)
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(th + 6, y)
        cv2.rectangle(frame, (x, y0 - th - 6), (x + tw + 6, y0), c, -1)
        cv2.putText(frame, t, (x + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return frame
