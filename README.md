# label_detector
"""
Classical CV detector: apples + oranges (no learning, no pre-trained models).

Pipeline:
  1. Resize + blur  (cheap, kills noise)
  2. HSV colour threshold per class  (the "region descriptor" = colour)
  3. Morphology open/close           (remove specks, fill holes)
  4. Connected components            (candidate regions)
  5. Distance transform peaks        (split touching fruit)
  6. Area + circularity filter       (decide what counts as a match)
  7. Draw boxes + labels + count

Usage:  python detect_fruit.py photo.jpg
Tip:    press 'q' to close the window. Output saved as result.jpg
"""
import sys
import cv2
import numpy as np

# ---- Tunable colour classes (OpenCV HSV: H 0-179, S/V 0-255) -------------
# Each class = list of (low, high) HSV ranges + a BGR draw colour.
CLASSES = {
    "orange":      ([((8, 120, 120), (22, 255, 255))], (0, 140, 255)),
    "apple":       ([((0, 120, 70), (7, 255, 255)),       # red wraps around hue 0
                     ((170, 120, 70), (179, 255, 255)),
                     ((35, 80, 60), (85, 255, 255))],     # green apples
                    (0, 0, 255)),
}

MIN_AREA_FRAC = 0.002   # ignore blobs smaller than 0.2% of the image
MIN_CIRCULARITY = 0.55  # 1.0 = perfect circle; filters out non-fruit shapes
PEAK_FRAC = 0.6         # lower = fewer splits of touching fruit


def class_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask


def find_instances(mask, min_area):
    """Return list of (cx, cy, radius) – one per fruit, splitting touching ones."""
    out = []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        blob = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255

        # circularity check on the whole blob (skips weird non-round things)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        per = cv2.arcLength(cnts[0], True)
        circ = 4 * np.pi * area / (per * per + 1e-6)

        # distance-transform peaks -> one peak per fruit
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        _, peaks = cv2.threshold(dist, PEAK_FRAC * dist.max(), 255, cv2.THRESH_BINARY)
        peaks = peaks.astype(np.uint8)
        m, _, _, cents = cv2.connectedComponentsWithStats(peaks)

        if m - 1 <= 1 and circ < MIN_CIRCULARITY:
            continue
        for j in range(1, m):
            cx, cy = cents[j]
            r = dist[int(cy), int(cx)]
            out.append((int(cx) + x, int(cy) + y, int(r)))
    return out


def main(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Can't read {path}")
    scale = 800 / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2HSV)
    min_area = MIN_AREA_FRAC * img.shape[0] * img.shape[1]

    counts = {}
    for name, (ranges, colour) in CLASSES.items():
        inst = find_instances(class_mask(hsv, ranges), min_area)
        counts[name] = len(inst)
        for cx, cy, r in inst:
            cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), colour, 2)
            cv2.putText(img, name, (cx - r, cy - r - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    print(counts)
    cv2.imwrite("result.jpg", img)
    cv2.imshow("result", img)
    cv2.waitKey(0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fruits.jpg")
