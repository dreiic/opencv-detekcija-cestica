"""Detekcija feromagnetnih cestica.

Pokretanje: python detect.py images/ predictions/
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

P = dict(
    red_weight=0.5,
    blur_sigma=2.0,
    bg_sigma=400,
    thresh_offset=20,   # strozi prag (za razdvajanje)
    grow_offset=5,      # blazi prag (za puni oblik)
    open_r=1,
    close_r=2,
    max_hole=300,
    min_core=20,
    min_depth=6,
    crack_r=4,
    crack_t=7,          # u procentima
    crack_blur=3.0,
    crack_min_len=150,
    level_step=32,
    max_level=12,
    min_area=60,
)

COLUMNS = ("centroid_x", "centroid_y", "area_px",
           "major_axis_px", "minor_axis_px", "orientation_deg")


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def feature_image(img, p):
    _, g, r = cv2.split(img.astype(np.float32))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = gray + p["red_weight"] * (r - g)
    f = cv2.GaussianBlur(f, (0, 0), p["blur_sigma"])
    # izravnavanje osvjetljenja
    f = f - cv2.GaussianBlur(f, (0, 0), p["bg_sigma"])
    lo, hi = np.percentile(f, [1, 99])
    return np.clip((f - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def segment(f, p, offset):
    t, _ = cv2.threshold(f, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (f > t + offset).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk(p["open_r"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(p["close_r"]))
    return fill_holes(mask, p["max_hole"])


def fill_holes(mask, max_hole):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < max_hole
    small[0] = False
    out = mask.copy()
    out[small[lab]] = 1
    return out


def find_cracks(img, p):
    # black-hat nad zamucenom slikom, prag relativan u odnosu na okolinu
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), p["crack_blur"])
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, disk(p["crack_r"]))
    depth = (closed.astype(np.float32) - gray) / (closed.astype(np.float32) + 1) * 100
    cracks = (depth > p["crack_t"]).astype(np.uint8)
    # kratke linije su uglavnom ogrebotine
    n, lab, st, _ = cv2.connectedComponentsWithStats(cracks, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= p["crack_min_len"]
    keep[0] = False
    return keep[lab].astype(np.uint8)


def split_touching(mask, p, f):
    # postepena erozija (preko distance transforma): kad se dio raspadne
    # na vise dovoljno dubokih dijelova, svaki je posebna cestica
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    cores = np.zeros(mask.shape, np.int32)
    next_label = 1

    n, comps, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    stack = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        stack.append((x, y, w, h, comps[y:y + h, x:x + w] == i, 0.0))

    while stack:
        x, y, w, h, part, level = stack.pop()
        d = dist[y:y + h, x:x + w]
        while True:
            level += 1
            eroded = (part & (d > level)).astype(np.uint8)
            k, lab, st, _ = cv2.connectedComponentsWithStats(eroded, connectivity=8)
            big = [j for j in range(1, k)
                   if st[j, cv2.CC_STAT_AREA] >= p["min_core"]
                   and d[lab == j].max() - level >= p["min_depth"]]
            if len(big) != 1 or level >= p["max_level"]:
                break
        if len(big) >= 2 and level <= p["max_level"]:
            for j in big:
                bx, by, bw, bh, _ = st[j]
                stack.append((x + bx, y + by, bw, bh,
                              lab[by:by + bh, bx:bx + bw] == j, level))
        else:
            cores[y:y + h, x:x + w][part] = next_label
            next_label += 1

    return grow_labels(cores, mask, f, p["level_step"])


def grow_labels(labels, mask, brightness, step):
    # uslovna dilatacija, prvo kroz svjetlije piksele
    lab = labels.astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    for level in list(range(255 - step, 0, -step)) + [0]:
        free = (mask > 0) & (brightness >= level) & (lab == 0)
        while free.any():
            grown = cv2.dilate(lab, kernel)
            new = free & (grown > 0)
            if not new.any():
                break
            lab[new] = grown[new]
            free &= ~new
    return lab.astype(np.int32)


def label_boxes(labels):
    ys, xs = np.nonzero(labels)
    if ys.size == 0:
        return {}
    ls = labels[ys, xs]
    order = np.argsort(ls, kind="stable")
    ls, ys, xs = ls[order], ys[order], xs[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ls)) + 1]
    ends = np.r_[starts[1:], ls.size]
    return {int(ls[s]): (int(xs[s:e].min()), int(ys[s:e].min()),
                         int(xs[s:e].max()) + 1, int(ys[s:e].max()) + 1)
            for s, e in zip(starts, ends)}


def measure(labels, min_area):
    rows = []
    for lab, (x0, y0, x1, y1) in label_boxes(labels).items():
        part = (labels[y0:y1, x0:x1] == lab).astype(np.uint8)
        area = int(part.sum())
        if area < min_area:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(cv2.findNonZero(part))
        w, h = w + 1, h + 1
        if w < h:
            w, h, angle = h, w, angle + 90
        rows.append(dict(centroid_x=cx + x0, centroid_y=cy + y0, area_px=area,
                         major_axis_px=w, minor_axis_px=h,
                         orientation_deg=angle % 180))
    return rows


def process(img, p=P):
    f = feature_image(img, p)
    strict = segment(f, p, p["thresh_offset"])
    loose = segment(f, p, p["grow_offset"]) | strict
    cut = strict & (1 - find_cracks(img, p))
    labels = split_touching(cut, p, f)
    labels = grow_labels(labels, strict, f, p["level_step"])
    labels = grow_labels(labels, loose, f, p["level_step"])
    extra = ((loose > 0) & (labels == 0)).astype(np.uint8)
    n, comps = cv2.connectedComponents(extra, connectivity=8)
    labels[comps > 0] = comps[comps > 0] + labels.max()
    return measure(labels, p["min_area"])


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([f"{r['centroid_x']:.2f}", f"{r['centroid_y']:.2f}", r["area_px"],
                        f"{r['major_axis_px']:.2f}", f"{r['minor_axis_px']:.2f}",
                        f"{r['orientation_deg']:.2f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for img_path in sorted(args.images.glob("*.jpg")):
        rows = process(cv2.imread(str(img_path)))
        write_csv(rows, args.out / f"{img_path.stem}.csv")
        print(img_path.name, len(rows))


if __name__ == "__main__":
    main()
