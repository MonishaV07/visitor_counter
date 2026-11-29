"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops.

Write order for one event (each step survives a kill; restart repairs whatever the kill cut off):
    crop (.part -> fsync -> rename)  ->  SQLite commit  ->  events.jsonl (fsync)  ->  events.log
SQLite is the source of truth. On startup, jsonl lines and log lines missing for committed rows are
re-created, and crops/.part files with no committed row are deleted.
"""
import json
import logging
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = self._open_db()

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)

        # Crash repair, in this order: jsonl, log, then orphan crops.
        self._reconcile_jsonl()
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")
        self._reconcile_log()
        self._remove_orphan_crops()
        
    def _open_db(self):
        """Open visitors.db. A new database is built in a temp file and renamed into place, so a kill
        during startup leaves either no database or a complete one, never one without its tables."""
        path = self.out / "visitors.db"
        if not path.exists():
            tmp = self.out / "visitors.db.init"
            for suffix in ("", "-wal", "-shm", "-journal"):
                Path(str(tmp) + suffix).unlink(missing_ok=True)
            init = sqlite3.connect(tmp)
            init.execute("PRAGMA journal_mode=WAL")
            init.executescript(SCHEMA)
            init.commit()
            init.close()
            os.replace(tmp, path)
        db = sqlite3.connect(path)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    # ---- startup repair -------------------------------------------------------------------------

    def _reconcile_jsonl(self):
        """Drop a torn last line, then re-append lines for committed rows that missed theirs."""
        path = self.out / "events.jsonl"
        lines = []
        if path.exists():
            for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
                if not raw.endswith("\n"):
                    continue
                try:
                    lines.append((raw, json.loads(raw)))
                except json.JSONDecodeError:
                    continue
        have = Counter((d["face_id"], d["event"], d["video_time_s"]) for _, d in lines)
        missing = []
        rows = self.db.execute("SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id")
        for face_id, event, t, x1, y1, x2, y2, crop in rows:
            if have[(face_id, event, t)] > 0:
                have[(face_id, event, t)] -= 1
            else:
                line = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": [x1, y1, x2, y2], "crop": crop}
                missing.append(json.dumps(line) + "\n")
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("".join(raw for raw, _ in lines) + "".join(missing))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _reconcile_log(self):
        """Re-log committed events whose events.log line was lost to a kill."""
        text = (self.out / "events.log").read_text(encoding="utf-8", errors="replace")
        logged = set(re.findall(r"crop=(\S+)", text))
        rows = self.db.execute("SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id")
        for face_id, event, t, x1, y1, x2, y2, crop in rows:
            if crop not in logged:
                self._log_event(face_id, event, t, [x1, y1, x2, y2], crop)

    def _remove_orphan_crops(self):
        """Delete half-written .part files and crops with no committed database row."""
        for p in self.out.glob("logs/*/*/*.part"):
            p.unlink(missing_ok=True)
        referenced = {r[0] for r in self.db.execute("SELECT crop FROM events")}
        for kind in ("entries", "exits"):
            for p in self.out.glob(f"logs/{kind}/*/*.jpg"):
                if p.relative_to(self.out).as_posix() not in referenced:
                    p.unlink(missing_ok=True)

    def recover_open_visits(self):
        """After a kill: give every visitor whose last event is an entry the exit it never got.

        The exit reuses the entry's crop, bbox and video time (the true last-seen time died with the
        process). Call once after Store() on a restart; a cleanly finished run has nothing to recover.
        """
        rows = self.db.execute(
            "SELECT face_id, video_time_s, x1, y1, x2, y2, crop FROM events e "
            "WHERE event = 'entry' AND id = (SELECT MAX(id) FROM events WHERE face_id = e.face_id)"
        ).fetchall()
        for face_id, t, x1, y1, x2, y2, crop in rows:
            self._persist(face_id, "exit", t, [x1, y1, x2, y2], (self.out / crop).read_bytes())
        return len(rows)

    # ---- faces ----------------------------------------------------------------------------------

    def load_faces(self):
        rows = self.db.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s):
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding) VALUES (?, ?, ?)",
            (round(video_s, 2), now_iso(), emb.astype(np.float32).tobytes()),
        )
        self.db.commit()
        return cur.lastrowid

    # ---- events ---------------------------------------------------------------------------------

    def add_event(self, ev):
        """Persist one entry/exit event (see the module docstring for the write order)."""
        ok, jpg = cv2.imencode(".jpg", ev.crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise OSError("could not encode face crop")
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        self._persist(ev.face_id, ev.event, t, bbox, jpg.tobytes())

    def _persist(self, face_id, event, t, bbox, jpg):
        folder = "entries" if event == "entry" else "exits"
        rel = f"logs/{folder}/{datetime.now():%Y-%m-%d}/{face_id}_{event}_{t:.2f}.jpg"
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)

        # The temp name does not end in .jpg, so a kill never leaves something that looks like a crop.
        tmp = path.with_name(path.name + ".part")
        with open(tmp, "wb") as f:
            f.write(jpg)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

        self.db.execute(
            "INSERT INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (face_id, event, t, *bbox, rel, now_iso()),
        )
        self.db.commit()
        line = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": bbox, "crop": rel}
        self.jsonl.write(json.dumps(line) + "\n")
        self.jsonl.flush()
        os.fsync(self.jsonl.fileno())
        self._log_event(face_id, event, t, bbox, rel)

    def _log_event(self, face_id, event, t, bbox, rel):
        self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", t, event, face_id, bbox, rel)

    def flush(self):
        """Event writes are already durable; this only commits stray transactions."""
        if self.db.in_transaction:
            self.db.commit()
        self.jsonl.flush()

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()