"""Build a RECONSTRUCTED baseline next to this project: a copy with the known slow behaviours restored.
Not the official unmodified repo. Label any numbers from it as reconstructed.

    python scripts/make_baseline.py
"""
import json
import re
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
DST = SRC.parent / "baseline_recon"
IGNORE = shutil.ignore_patterns(".venv", ".git", "data", "__pycache__", ".pytest_cache", "out", "out_*",
                                "kill_*", "opt_check*", "final_*", "demo*", "sample_output")

ORIG_RECOGNITION = r'''"""ArcFace embeddings and the per-visitor gallery they are matched against."""
import cv2
import numpy as np


class Embedder:
    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def embed(self, aligned_bgr):
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})
        v = out[0][0]
        return v / np.linalg.norm(v)


class Gallery:
    def __init__(self, threshold, max_per_id=8):
        self.threshold = threshold
        self.max_per_id = max_per_id
        self.embs = {}
        self._matrix = None

    def add(self, face_id, emb):
        lst = self.embs.setdefault(face_id, [])
        lst.append(emb.astype(np.float32))
        if len(lst) > self.max_per_id:
            lst = lst[:1] + lst[2:]  # bug kept: never written back, so the gallery grows forever
        self._matrix = None

    def similarity(self, face_id, emb):
        return float(np.max(np.stack(self.embs[face_id]) @ emb)) if face_id in self.embs else -1.0

    def match(self, emb):
        if not self.embs:
            return None, -1.0
        if self._matrix is None:
            ids = [fid for fid, lst in self.embs.items() for _ in lst]
            self._matrix = (np.array(ids), np.stack([e for lst in self.embs.values() for e in lst]))
        ids, mat = self._matrix
        sims = mat @ emb
        i = int(np.argmax(sims))
        best_id, best = int(ids[i]), float(sims[i])
        return (best_id if best >= self.threshold else None), best
'''


def patch(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{path.name}: could not find {old!r}"
    path.write_text(text.replace(old, new), encoding="utf-8")


if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=IGNORE)
v = DST / "vcount"

(v / "recognition.py").write_text(ORIG_RECOGNITION, encoding="utf-8")

# New ONNX session on every detection call.
patch(v / "detector.py", "outputs = self.session.run(None, {self.input_name: blob})",
      "import onnxruntime as ort\n"
      "        outputs = ort.InferenceSession(str(self.model_path), providers=[\"CPUExecutionProvider\"])"
      ".run(None, {self.input_name: blob})")

# Eager crops and a 48-frame queue.
patch(v / "pipeline.py", "partial(crop_face, frame, tr.det.bbox.copy())", "crop_face(frame, tr.det.bbox.copy())")
patch(v / "pipeline.py", "partial(crop_face, frame, bbox)", "crop_face(frame, bbox)")
p = v / "pipeline.py"
p.write_text(re.sub(r"PREFETCH_FRAMES = \d+", "PREFETCH_FRAMES = 48", p.read_text(encoding="utf-8")), encoding="utf-8")

# Re-embed every cycle, no mirror throttle.
cfg_path = DST / "config.json"
cfg = json.loads(cfg_path.read_text())
cfg["reverify_s"] = 0
cfg.pop("mirror_every", None)
cfg_path.write_text(json.dumps(cfg, indent=2))
print(f"reconstructed baseline written to {DST}")