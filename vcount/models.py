"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    n = num_threads if num_threads > 0 else (os.cpu_count() or 1)
    cv2.setNumThreads(n)
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    # A single inter-op worker avoids oversubscribing CPU-only laptops.
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    detector_session = _session(cfg["models"]["detector"], n)
    recognizer_session = _session(cfg["models"]["recognizer"], n)
    detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"], session=detector_session)
    embedder = Embedder(recognizer_session)
    return detector, embedder
