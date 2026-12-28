"""Run detection, tracking and cross-camera grouping, save to SQLite, and score it."""
import argparse
import csv
import json
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np
from silhouettes import SilhouetteDetector, cut_out, mask_for, polygons

from crosscam.appearance import hsv_histogram
from crosscam.identity import group_identities, pairwise_scores, seen_together
from crosscam.models import Tracklet
from crosscam.tracker import IoUTracker
from crosscam.video import FrameSampler, VideoSource

# Cosine thresholds are untuned starting points; HSV similarities run higher than OSNet's.
THRESHOLDS = {"hsv": 0.80, "osnet": 0.65}
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, created TEXT, settings TEXT);
CREATE TABLE IF NOT EXISTS tracklets(
  run_id INTEGER REFERENCES runs(id), tracklet_id TEXT, camera TEXT, start REAL, end REAL,
  observations INTEGER, embedding TEXT, identity INTEGER, PRIMARY KEY(run_id, tracklet_id));
CREATE TABLE IF NOT EXISTS observations(
  run_id INTEGER REFERENCES runs(id), tracklet_id TEXT, time REAL,
  x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, embedding BLOB);
CREATE TABLE IF NOT EXISTS silhouettes(
  run_id INTEGER REFERENCES runs(id), tracklet_id TEXT, time REAL, polygons TEXT);
"""


def camera_name(path: Path) -> str:
    match = re.search(r"\.(G\d+)(\.|$)", path.stem)
    return match[1] if match else path.stem


def start_seconds(path: Path) -> int:
    """Clock time from a MEVA filename (date.start.end.site.camera); 0 for other names."""
    match = re.match(r"[\d-]+\.(\d\d)-(\d\d)-(\d\d)\.", path.name)
    return int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3]) if match else 0


def osnet_describer(checkpoint: Path, device: str):
    import torch

    from crosscam.reid import OSNetConfig, OSNetEncoder

    encoder = OSNetEncoder(OSNetConfig(checkpoint_path=checkpoint, device=device))

    def describe(crop):
        rgb = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
        return encoder.encode(tensor)[0].tolist()

    return describe


def accurate_detector(device: str, size: int, confidence: float):
    """Larger pretrained model at high resolution, for small and distant people."""
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )

    from crosscam.detection import PersonDetector

    detector = PersonDetector(device, confidence)
    model = fasterrcnn_resnet50_fpn_v2(
        weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
        min_size=size, max_size=size * 16 // 9,
    )
    detector.model = model.to(detector.device).eval()
    return detector


def process_video(path, detector, describe, sample_fps, offset, mask_crops=False):
    """Return per-tracklet features, times and crops, plus boxes by frame."""
    camera = camera_name(path)
    tracker = IoUTracker(iou_threshold=0.30, max_missed_seconds=10 / sample_fps)
    sampler = FrameSampler(sample_fps)
    found = defaultdict(lambda: {"features": [], "times": [], "crops": [], "boxes": [], "outlines": []})
    boxes = {}
    for packet in VideoSource(path, camera).frames():
        if not sampler.should_sample(packet):
            continue
        frame = packet.frame_bgr
        height, width = frame.shape[:2]
        people = tracker.update(detector.predict(frame), timestamp_seconds=packet.timestamp_seconds)
        boxes[packet.frame_index] = []
        for person in people:
            x1, y1, x2, y2 = (int(v) for v in person.box)
            crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            if crop.size == 0:
                continue
            key = f"{camera}:{person.track_id}"
            mask = mask_for(getattr(detector, "masks", []), (x1, y1, x2, y2))
            if mask_crops and mask is not None:
                crop = cut_out(crop, mask)
            feature = describe(crop)
            if not feature:
                continue
            found[key]["features"].append(feature)
            found[key]["boxes"].append((x1, y1, x2, y2))
            found[key]["outlines"].append([] if mask is None else polygons(mask, x1, y1))
            found[key]["times"].append(packet.timestamp_seconds + offset)
            found[key]["crops"].append(cv2.resize(crop, (64, 128)))
            boxes[packet.frame_index].append((key, (x1, y1, x2, y2)))
    return found, boxes


def draw_video(path, boxes, identity, output, sample_fps):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    current, age, index = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index in boxes:
            current, age = boxes[index], 0
        if age <= fps / sample_fps:
            for key, (x1, y1, x2, y2) in current:
                if key not in identity:
                    continue
                number = identity[key]
                color = tuple(int(v) for v in np.random.default_rng(number).integers(60, 256, 3))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"P{number} ({key})", (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        writer.write(frame)
        age += 1
        index += 1
    cap.release()
    writer.release()


def run(args, detector=None, describe=None) -> Path:
    videos = sorted(p for p in args.videos.iterdir()
                    if p.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"})
    if not videos:
        raise SystemExit(f"No videos in {args.videos}")
    if args.mask_crops and not args.silhouettes:
        raise SystemExit("--mask-crops needs --silhouettes")
    if detector is None:
        if args.silhouettes:
            detector = SilhouetteDetector(args.device, args.detector_size, args.confidence)
        elif args.detector == "accurate":
            detector = accurate_detector(args.device, args.detector_size, args.confidence)
        else:
            from crosscam.detection import PersonDetector
            detector = PersonDetector(args.device, args.confidence)
    if describe is None:
        if args.model == "osnet":
            if args.checkpoint is None:
                raise SystemExit("--model osnet needs --checkpoint")
            describe = osnet_describer(args.checkpoint, args.device)
        else:
            describe = hsv_histogram
    folder = args.model + ("-outline" if args.silhouettes else "") + (
        "-cutout" if args.mask_crops else "")
    out = args.output / folder
    (out / "crops").mkdir(parents=True, exist_ok=True)
    origin = min(start_seconds(p) for p in videos)
    tracklets, counts, all_boxes, observed = [], {}, {}, {}
    for path in videos:
        offset = start_seconds(path) - origin
        print(f"{camera_name(path)}: processing (offset {offset}s)")
        found, all_boxes[path] = process_video(
            path, detector, describe, args.sample_fps, offset, args.mask_crops)
        for key, data in sorted(found.items()):
            if len(data["features"]) < args.min_observations:
                continue
            mean = np.mean(np.asarray(data["features"], dtype=np.float64), axis=0)
            tracklets.append(Tracklet(key, camera_name(path), min(data["times"]),
                                      max(data["times"]), mean.tolist()))
            counts[key] = len(data["features"])
            observed[key] = data
            crops = data["crops"]
            picks = np.linspace(0, len(crops) - 1, min(8, len(crops))).astype(int)
            cv2.imwrite(str(out / "crops" / f"{key.replace(':', '_')}.jpg"),
                        np.hstack([crops[i] for i in picks]))
    threshold = args.threshold if args.threshold is not None else THRESHOLDS[args.model]
    conflicts = seen_together(
        {k: dict(zip(d["times"], d["boxes"], strict=True)) for k, d in observed.items()})
    identity = group_identities(tracklets, threshold, conflicts=conflicts)

    db = sqlite3.connect(args.output / "crosscam.sqlite")
    with db:
        db.executescript(SCHEMA)
        settings = {"folder": folder, "model": args.model, "threshold": threshold, "sample_fps": args.sample_fps,
                    "min_observations": args.min_observations, "detector": args.detector,
                    "detector_size": args.detector_size, "confidence": args.confidence,
                    "videos": [p.name for p in videos]}
        run_id = db.execute("INSERT INTO runs(created, settings) VALUES(?, ?)",
                            (datetime.now().isoformat(timespec="seconds"),
                             json.dumps(settings))).lastrowid
        db.executemany("INSERT INTO tracklets VALUES(?,?,?,?,?,?,?,?)", [
            (run_id, t.tracklet_id, t.camera_id, t.start_time, t.end_time,
             counts[t.tracklet_id], json.dumps(t.embedding), identity[t.tracklet_id])
            for t in tracklets])
        db.executemany("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?)", [
            (run_id, key, time, *box, np.asarray(feature, dtype=np.float32).tobytes())
            for key, data in observed.items()
            for time, box, feature in zip(
                data["times"], data["boxes"], data["features"], strict=True)])
        db.executemany("INSERT INTO silhouettes VALUES(?,?,?,?)", [
            (run_id, key, time, json.dumps(outline))
            for key, data in observed.items()
            for time, outline in zip(data["times"], data["outlines"], strict=True) if outline])
    db.close()

    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tracklet_id", "camera", "from", "to", "predicted", "person"])
        for t in tracklets:
            offset = next(start_seconds(p) - origin for p in videos
                          if camera_name(p) == t.camera_id)
            times = [f"{int(s - offset) // 60:02d}:{int(s - offset) % 60:02d}"
                     for s in (t.start_time, t.end_time)]
            writer.writerow([t.tracklet_id, t.camera_id, *times, identity[t.tracklet_id], ""])
    for path in videos:
        draw_video(path, all_boxes[path], identity, out / f"{camera_name(path)}.mp4",
                   args.sample_fps)
    print(f"Run {run_id}: {len(tracklets)} tracklets, {len(set(identity.values()))} "
          f"identities. Results in {out}")
    return out


def overlap(a, b) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    both = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / union if union > 0 else 0.0


def carry_labels(db, reference_run: int, truth: dict, sightings: dict) -> dict:
    """Give a new run's tracks the labels of overlapping boxes in the labelled run."""
    known = defaultdict(list)
    for key, time, *box in db.execute(
            "SELECT tracklet_id, time, x1, y1, x2, y2 FROM observations WHERE run_id=?",
            (reference_run,)):
        if key in truth:
            known[key.split(":")[0], round(time, 1)].append((box, truth[key]))
    carried = {}
    for key, frames in sightings.items():
        votes = defaultdict(int)
        for time, box in frames.items():
            near = known[key.split(":")[0], round(time, 1)]
            best = max(near, key=lambda item: overlap(box, item[0]), default=None)
            if best and overlap(box, best[0]) >= 0.5:
                votes[best[1]] += 1
        if votes and max(votes.values()) * 2 > len(frames):
            carried[key] = max(votes, key=votes.get)
    return carried


def score(args) -> list[tuple[float, dict]]:
    with args.labels.open(encoding="utf-8-sig", newline="") as stream:
        truth = {r["tracklet_id"]: r["person"].strip().upper()
                 for r in csv.DictReader(stream) if r["person"].strip()}
    db = sqlite3.connect(args.output / "crosscam.sqlite")
    runs = db.execute("SELECT id, settings FROM runs ORDER BY id DESC").fetchall()
    match = next(((i, s) for i, s in runs if json.loads(s)["model"] == args.model
                  and args.run_id in (None, i)), None)
    if match is None:
        raise SystemExit(f"No saved {args.model} run")
    rows = db.execute("SELECT tracklet_id, camera, start, end, embedding, identity "
                      "FROM tracklets WHERE run_id=?", (match[0],)).fetchall()
    sightings = defaultdict(dict)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='observations'").fetchone():
        for key, time, *box in db.execute(
                "SELECT tracklet_id, time, x1, y1, x2, y2 FROM observations WHERE run_id=?",
                (match[0],)):
            sightings[key][time] = box
    conflicts = seen_together(sightings) if sightings else None
    if args.reference_run is not None:
        truth = carry_labels(db, args.reference_run, truth, sightings)
    print(f"Scoring run {match[0]} with {len(truth)} labelled tracks")
    db.close()
    tracklets = [Tracklet(r[0], r[1], r[2], r[3], json.loads(r[4])) for r in rows]
    saved = json.loads(match[1])["threshold"]
    stored = {r[0]: r[5] for r in rows}
    print("Saved run, all pairs:   ", pairwise_scores(stored, truth))
    print("Saved run, cross-camera:", pairwise_scores(stored, truth, cross_camera_only=True))
    results = []
    for threshold in sorted({saved, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95}):
        result = pairwise_scores(group_identities(tracklets, threshold, conflicts=conflicts), truth)
        results.append((threshold, result))
        print(f"threshold {threshold:.2f}: {result}")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "score"))
    parser.add_argument("--videos", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "global")
    parser.add_argument("--model", choices=("hsv", "osnet"), default="hsv")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--silhouettes", action="store_true", help="outline each person")
    parser.add_argument("--mask-crops", action="store_true", help="hide background in crops")
    parser.add_argument("--run-id", type=int, help="score this run instead of the newest")
    parser.add_argument("--reference-run", type=int, help="run the labels were written for")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--detector", choices=("accurate", "fast"), default="accurate")
    parser.add_argument("--detector-size", type=int, default=1080)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--min-observations", type=int, default=3)
    args = parser.parse_args(argv)
    if args.command == "score" and args.labels is None:
        parser.error("score needs --labels")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments) if arguments.command == "run" else score(arguments)
