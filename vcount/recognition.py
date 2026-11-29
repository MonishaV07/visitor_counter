"""ArcFace embeddings and the per-visitor gallery they are matched against."""
import cv2
import numpy as np


class Embedder:
    """InsightFace ArcFace (w600k_mbf). Takes an aligned 112x112 BGR crop, as InsightFace does."""

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def embed(self, aligned_bgr):
        # Same preprocessing as insightface ArcFaceONNX: (x - 127.5) / 127.5, BGR -> RGB via swapRB.
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})
        v = out[0][0]
        # Unit length, so the dot product of two embeddings is their cosine similarity.
        return v / np.linalg.norm(v)


class Gallery:
    """Up to `max_per_id` embeddings per face_id; a query matches the id holding its most similar embedding.

    All embeddings live in one preallocated matrix, so match() is a single matrix-vector product and
    add() never rebuilds anything. Once an id is full, the oldest non-registration embedding is
    overwritten in place (the registration embedding, index 0, is always kept).
    """

    def __init__(self, threshold, max_per_id=8, dim=512):
        self.threshold = threshold
        self.max_per_id = max_per_id
        self.embs = {}  # face_id -> list of row indices into _mat, oldest first; [0] is the registration embedding
        self._mat = np.empty((64, dim), np.float32)
        self._ids = np.empty(64, np.int64)  # row -> face_id
        self._n = 0  # rows in use

    def _new_row(self):
        if self._n == len(self._mat):  # grow geometrically
            self._mat = np.concatenate([self._mat, np.empty_like(self._mat)])
            self._ids = np.concatenate([self._ids, np.empty_like(self._ids)])
        self._n += 1
        return self._n - 1

    def add(self, face_id, emb):
        rows = self.embs.setdefault(face_id, [])
        if len(rows) < self.max_per_id:
            r = self._new_row()
            self._ids[r] = face_id
            rows.append(r)
        else:
            # Full: recycle the oldest extra embedding's row and make it the newest.
            r = rows.pop(1)
            rows.append(r)
        self._mat[r] = emb

    def similarity(self, face_id, emb):
        rows = self.embs.get(face_id)
        return float(np.max(self._mat[rows] @ emb)) if rows else -1.0

    def match(self, emb):
        """Best (face_id, similarity); face_id is None when nothing reaches the threshold."""
        if self._n == 0:
            return None, -1.0
        sims = self._mat[: self._n] @ emb
        i = int(np.argmax(sims))
        best_id, best = int(self._ids[i]), float(sims[i])
        return (best_id if best >= self.threshold else None), best