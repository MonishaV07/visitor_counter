import json
import sqlite3

import cv2
import numpy as np

from vcount.visits import Visits
from vcount.store import Store


def test_visit_opens_once_and_closes_after_grace():
    visits = Visits(exit_grace_s=2.0)
    box = np.array([1, 2, 20, 30], dtype=np.float32)
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    first = visits.seen(7, 1.0, box, crop, 1.0, box, crop)
    assert first is not None and first.event == "entry"
    assert visits.seen(7, 2.0, box, crop, 1.0, box, crop) is None
    assert visits.expire(3.5) == []
    closed = visits.expire(4.1)
    assert len(closed) == 1 and closed[0].event == "exit"
    assert closed[0].video_time_s == 2.0


def test_store_writes_decodable_crop_db_and_jsonl(tmp_path):
    store = Store(tmp_path)
    box = np.array([2, 3, 18, 22], dtype=np.float32)
    crop = np.full((24, 20, 3), 127, dtype=np.uint8)
    face_id = store.add_face(np.ones(512, dtype=np.float32) / np.sqrt(512), 0.5)

    class Event:
        pass
    ev = Event()
    ev.face_id, ev.event, ev.video_time_s, ev.bbox, ev.crop = face_id, "entry", 1.25, box, crop
    store.add_event(ev)
    store.close()

    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert cv2.imread(str(tmp_path / event["crop"])) is not None
    db = sqlite3.connect(tmp_path / "visitors.db")
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    db.close()
    assert f"crop={event['crop']}" in (tmp_path / "events.log").read_text()


def test_store_rebuilds_missing_jsonl_after_restart(tmp_path):
    store = Store(tmp_path)
    box = np.array([1, 1, 15, 15], dtype=np.float32)
    crop = np.full((16, 16, 3), 90, dtype=np.uint8)
    face_id = store.add_face(np.ones(512, dtype=np.float32) / np.sqrt(512), 0.0)

    class Event:
        pass
    ev = Event()
    ev.face_id, ev.event, ev.video_time_s, ev.bbox, ev.crop = face_id, "entry", 2.0, box, crop
    store.add_event(ev)
    store.close()

    # Simulate a hard process termination after the SQLite commit but before JSONL append.
    (tmp_path / "events.jsonl").write_text("", encoding="utf-8")
    reopened = Store(tmp_path)
    reopened.close()
    recovered = json.loads((tmp_path / "events.jsonl").read_text().strip())
    assert recovered["face_id"] == face_id
    assert recovered["event"] == "entry"
    assert cv2.imread(str(tmp_path / recovered["crop"])) is not None
