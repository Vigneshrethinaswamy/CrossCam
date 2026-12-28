"""Follow one global identity across cameras, using a saved pipeline run."""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np
import streamlit as st
from run_pipeline import camera_name, start_seconds

VIDEO_TYPES = {".avi", ".mp4", ".mov", ".mkv"}


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def latest_runs(db: sqlite3.Connection) -> dict[str, tuple[int, dict]]:
    """Newest run per model that saved boxes."""
    query = ("SELECT id, settings FROM runs WHERE id IN "
             "(SELECT DISTINCT run_id FROM observations) ORDER BY id")
    found = [(i, json.loads(s)) for i, s in db.execute(query)]
    return {s.get("folder", s["model"]): (i, s) for i, s in found}


def highlighted_frame(path: Path, seconds: float, box, label: str, outline=None):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(seconds * (cap.get(cv2.CAP_PROP_FPS) or 30)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    x1, y1, x2, y2 = box
    shaded = (frame * 0.45).astype(frame.dtype)
    if outline:
        shapes = [np.array(points, dtype=np.int32) for points in outline]
        inside = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(inside, shapes, 1)
        shaded[inside == 1] = frame[inside == 1]
        cv2.polylines(shaded, shapes, True, (0, 220, 255), 2)
    else:
        shaded[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
        cv2.rectangle(shaded, (x1, y1), (x2, y2), (0, 220, 255), 3)
    cv2.putText(shaded, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 220, 255), 2)
    return cv2.cvtColor(shaded, cv2.COLOR_BGR2RGB)


st.set_page_config(page_title="CrossCam", layout="wide")
st.title("CrossCam: follow a person")
output = Path(st.sidebar.text_input("Results folder", str(ROOT / "outputs" / "global")))
videos_dir = Path(st.sidebar.text_input("Videos folder", str(ROOT / "data")))
database = output / "crosscam.sqlite"
if not database.is_file():
    st.info("No database found. Run scripts/run_pipeline.py first.")
    st.stop()
db = sqlite3.connect(database)
runs = latest_runs(db)
if not runs:
    st.info("No run with saved boxes. Run the pipeline again.")
    st.stop()
model = st.sidebar.selectbox("Run", sorted(runs, reverse=True))
run_id, settings = runs[model]
videos = {camera_name(videos_dir / n): videos_dir / n for n in settings["videos"]
          if Path(n).suffix.lower() in VIDEO_TYPES}
origin = min(start_seconds(p) for p in videos.values())
rows = db.execute("SELECT tracklet_id, camera, start, end, identity FROM tracklets "
                  "WHERE run_id=? ORDER BY start", (run_id,)).fetchall()
people: dict[int, list] = {}
for row in rows:
    people.setdefault(row[4], []).append(row)
# People seen by the most cameras come first.
order = sorted(people, key=lambda p: (-len({r[1] for r in people[p]}), p))
person = st.sidebar.selectbox(
    "Person", order,
    format_func=lambda p: f"P{p} ({len({r[1] for r in people[p]})} cameras)")
sightings = people[person]

st.subheader(f"Where P{person} was seen")
st.caption("Times are on the shared clock. Matches are model estimates, not confirmed identity.")
st.dataframe([{"camera": c, "from": clock(a), "to": clock(b), "track": t}
              for t, c, a, b, _ in sightings], hide_index=True)

st.subheader("Pictures")
for track, camera, *_ in sightings:
    picture = output / settings.get("folder", model) / "crops" / f"{track.replace(':', '_')}.jpg"
    if picture.is_file():
        st.image(str(picture), caption=f"{camera}, {track}")

st.subheader("In the scene")
track = st.selectbox("Track", [r[0] for r in sightings])
boxes = db.execute("SELECT time, x1, y1, x2, y2 FROM observations "
                   "WHERE run_id=? AND tracklet_id=? ORDER BY time", (run_id, track)).fetchall()
index = st.slider("Step through the track", 0, len(boxes) - 1, 0) if len(boxes) > 1 else 0
time, *box = boxes[index]
camera = track.split(":")[0]
path = videos.get(camera)
if path is None or not path.is_file():
    st.warning("Video not found. Check the videos folder.")
else:
    outline = None
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='silhouettes'").fetchone():
        found = db.execute("SELECT polygons FROM silhouettes WHERE run_id=? AND "
                           "tracklet_id=? AND time=?", (run_id, track, time)).fetchone()
        outline = json.loads(found[0]) if found else None
    frame = highlighted_frame(
        path, time - (start_seconds(path) - origin), box, f"P{person}", outline)
    if frame is None:
        st.warning("Could not read that frame.")
    else:
        st.image(frame, caption=f"{camera} at {clock(time)}")
db.close()
