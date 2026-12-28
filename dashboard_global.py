"""Watch one person across cameras, with a human confirming every match."""
import io
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from run_pipeline import camera_name, start_seconds

from crosscam.appearance import hsv_histogram
from crosscam.identity import seen_together
from crosscam.models import Tracklet
from crosscam.review import candidates, decide, decisions, similarity

VIDEO_TYPES = {".avi", ".mp4", ".mov", ".mkv"}
YELLOW = (0, 220, 255)


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def read_frame(path: str, seconds: float):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(seconds * (cap.get(cv2.CAP_PROP_FPS) or 30)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def mark(frame, box, outline):
    """Dim the scene and keep the watched person bright."""
    shaded = (frame * 0.45).astype(frame.dtype)
    inside = np.zeros(frame.shape[:2], np.uint8)
    if outline:
        shapes = [np.array(points, dtype=np.int32) for points in outline]
        cv2.fillPoly(inside, shapes, 1)
    else:
        shapes = []
        inside[box[1]:box[3], box[0]:box[2]] = 1
    shaded[inside == 1] = frame[inside == 1]
    if shapes:
        cv2.polylines(shaded, shapes, True, YELLOW, 3)
    else:
        cv2.rectangle(shaded, tuple(box[:2]), tuple(box[2:]), YELLOW, 3)
    return shaded


def to_rgb(frame, width=960):
    height = round(frame.shape[0] * width / frame.shape[1])
    return cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False)
def clip(path: str, offset: float, sightings: tuple, outlines: str):
    """Short looping GIF of one track, which plays in any browser."""
    shapes = json.loads(outlines)
    picks = np.linspace(0, len(sightings) - 1, min(20, len(sightings))).astype(int)
    frames = []
    for time, *box in (sightings[i] for i in picks):
        frame = read_frame(path, time - offset)
        if frame is not None:
            frames.append(Image.fromarray(to_rgb(mark(frame, box, shapes.get(str(time))), 640)))
    if not frames:
        return None
    buffer = io.BytesIO()
    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:],
                   duration=250, loop=0)
    return buffer.getvalue()


@st.cache_data(show_spinner=False)
def colour(path: str, offset: float, sighting: tuple):
    time, x1, y1, x2, y2 = sighting
    frame = read_frame(path, time - offset)
    return None if frame is None else hsv_histogram(frame[y1:y2, x1:x2])


st.set_page_config(page_title="CrossCam", layout="wide")
st.title("CrossCam: watch and review")
output = Path(st.sidebar.text_input("Results folder", str(ROOT / "outputs" / "global")))
videos_dir = Path(st.sidebar.text_input("Videos folder", str(ROOT / "data")))
if not (output / "crosscam.sqlite").is_file():
    st.info("No database found. Run scripts/run_pipeline.py first.")
    st.stop()
db = sqlite3.connect(output / "crosscam.sqlite")
runs = {}
for number, text in db.execute("SELECT id, settings FROM runs WHERE id IN "
                               "(SELECT DISTINCT run_id FROM observations) ORDER BY id DESC"):
    info = json.loads(text)
    runs[f"Run {number}: {info.get('folder', info['model'])}"] = (number, info)
if not runs:
    st.info("No run with saved boxes. Run the pipeline again.")
    st.stop()
run_id, settings = runs[st.sidebar.selectbox("Run", list(runs))]
videos = {camera_name(videos_dir / n): videos_dir / n for n in settings["videos"]
          if Path(n).suffix.lower() in VIDEO_TYPES}
origin = min(start_seconds(p) for p in videos.values())
offsets = {camera: start_seconds(p) - origin for camera, p in videos.items()}

tracks, groups = {}, {}
for key, camera, start, end, embedding, group in db.execute(
        "SELECT tracklet_id, camera, start, end, embedding, identity FROM tracklets "
        "WHERE run_id=? ORDER BY start", (run_id,)):
    tracks[key] = Tracklet(key, camera, start, end, json.loads(embedding))
    groups[key] = group
boxes = defaultdict(list)
for key, time, *box in db.execute(
        "SELECT tracklet_id, time, x1, y1, x2, y2 FROM observations WHERE run_id=? "
        "ORDER BY time", (run_id,)):
    boxes[key].append((time, *box))
outlines = defaultdict(dict)
if db.execute("SELECT 1 FROM sqlite_master WHERE name='silhouettes'").fetchone():
    for key, time, shape in db.execute(
            "SELECT tracklet_id, time, polygons FROM silhouettes WHERE run_id=?", (run_id,)):
        outlines[key][str(time)] = json.loads(shape)
conflicts = seen_together({k: {s[0]: s[1:] for s in v} for k, v in boxes.items()})


def picture(key):
    path = output / settings.get("folder", settings["model"]) / "crops"
    path = path / f"{key.replace(':', '_')}.jpg"
    if path.is_file():
        st.image(str(path))


def footage(key):
    path = videos.get(tracks[key].camera_id)
    data = None
    if path and path.is_file():
        data = clip(str(path), offsets[tracks[key].camera_id], tuple(boxes[key]),
                    json.dumps(outlines[key]))
    if data:
        st.image(data)
    else:
        st.caption("Video not available.")


def label(key):
    track = tracks[key]
    return f"{key}  {clock(track.start_time)} to {clock(track.end_time)}"


st.sidebar.markdown("### Who to watch")
anchor = st.sidebar.selectbox("A sighting you know is them", list(tracks), format_func=label)
with st.sidebar:
    picture(anchor)
minimum = st.sidebar.slider("Alert when similarity is at least", 0.3, 0.95, 0.70, 0.05)
answers = decisions(db, run_id, anchor)
waiting = candidates(tracks, groups, anchor, answers, conflicts, minimum)
confirmed = [anchor] + [k for k, v in answers.items() if v == "yes" and k in tracks]

watch, timeline, live = st.tabs([f"Alerts ({len(waiting)})", "Timeline", "All cameras"])

with watch:
    if not waiting:
        st.success("Nothing waiting for review.")
    else:
        st.warning(f"{len(waiting)} possible sightings need your decision.")
        item = waiting[0]
        key = item["track"]
        st.subheader(f"Is this the same person? {label(key)}")
        left, right = st.columns(2)
        with left:
            st.caption(f"Possible sighting, camera {tracks[key].camera_id}")
            picture(key)
            footage(key)
        with right:
            st.caption(f"Closest confirmed sighting: {label(item['closest'])}")
            picture(item["closest"])
            footage(item["closest"])
        for name, ok in item["checks"].items():
            st.write(f"{'✅' if ok else '❌'} {name}")
        st.write(f"Appearance similarity {item['score']:.2f} (not a probability)")
        first, second = (videos.get(tracks[k].camera_id) for k in (key, item["closest"]))
        if first and second and first.is_file() and second.is_file():
            pair = [colour(str(p), offsets[tracks[k].camera_id], boxes[k][len(boxes[k]) // 2])
                    for p, k in ((first, key), (second, item["closest"]))]
            if all(pair):
                st.write(f"Clothing color similarity {similarity(*pair):.2f} (weak second check)")
        yes, no = st.columns(2)
        if yes.button("Yes, same person", type="primary"):
            decide(db, run_id, anchor, key, "yes")
            st.rerun()
        if no.button("No, different person"):
            decide(db, run_id, anchor, key, "no")
            st.rerun()

with timeline:
    rows = [{"camera": tracks[k].camera_id, "from": tracks[k].start_time,
             "to": tracks[k].end_time + 1, "status": "confirmed", "track": k}
            for k in confirmed]
    rows += [{"camera": tracks[c["track"]].camera_id, "from": tracks[c["track"]].start_time,
              "to": tracks[c["track"]].end_time + 1, "status": "unreviewed",
              "track": c["track"]} for c in waiting]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X("from:Q", title="seconds on the shared clock"), x2="to:Q",
        y="camera:N", color="status:N", tooltip=["track", "status"]).properties(width="container")
    st.altair_chart(chart)
    reviewed = [k for k in answers if k in tracks]
    if reviewed:
        chosen = st.selectbox("Change an earlier answer", reviewed,
                              format_func=lambda k: f"{label(k)}: {answers[k]}")
        if st.button("Withdraw this answer"):
            decide(db, run_id, anchor, chosen, None)
            st.rerun()

with live:
    last = int(max(t.end_time for t in tracks.values())) + 1
    moment = st.slider("Time on the shared clock (seconds)", 0, last,
                       int(tracks[anchor].start_time))
    for column, (camera, path) in zip(st.columns(len(videos)), sorted(videos.items()),
                                      strict=True):
        with column:
            frame = read_frame(str(path), moment - offsets[camera]) if path.is_file() else None
            if frame is None:
                st.caption(f"{camera}: no picture at this time")
                continue
            status = "not seen"
            for key in confirmed:
                if tracks[key].camera_id != camera:
                    continue
                near = min(boxes[key], key=lambda s: abs(s[0] - moment))
                if abs(near[0] - moment) <= 0.6:
                    frame = mark(frame, near[1:], outlines[key].get(str(near[0])))
                    status = "confirmed sighting"
            st.image(to_rgb(frame), caption=f"{camera} at {clock(moment)}: {status}")
db.close()
