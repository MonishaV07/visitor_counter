# Visitor Counter: CPU-Optimized

**Demo video:** https://youtu.be/cTKw9t8FZH4

YOLOv8n-face + ArcFace visitor counter, optimized for CPU-only machines and made crash-safe. The model weights, event schema, CLI flags and evaluator are unchanged.

## Hardware used for testing

- CPU: 11th Gen Intel Core i3-1115G4 @ 3.00 GHz (4 logical cores)
- GPU: none (CPU-only)
- RAM: 7,991 MB
- OS: Windows 11 Home, Python 3.12.5, ONNX Runtime 1.31.1

## What was changed

1. **Detector session reuse:** the ONNX session is created once at startup.
2. **Bounded gallery:** each visitor keeps at most 8 embeddings in one preallocated matrix. The original never capped it, so matching slowed down over a run.
3. **Fewer embeddings:** once a track has a `face_id`, it is re-embedded at most every `reverify_s` seconds (config, default 0.5). Set `0` for the original every-cycle behaviour.
4. **Lazy crops:** face crops are cut only when an entry or exit event needs them.
5. **Smaller prefetch queue:** 48 frames reduced to 6, which lowered latency and peak memory on 4K video.
6. **Crash-safe persistence:** crop (`.part`, fsync, rename), then SQLite commit, then `events.jsonl` (fsync), then `events.log`.
7. **Startup repair:** missing JSONL and log lines are rebuilt from the database. Orphan crops and `.part` files are deleted. A new database is built in a temp file and renamed, so a kill at startup cannot leave an empty database.
8. **Open-visit recovery:** `run.py` calls `store.recover_open_visits()` so a visit left open by a kill gets its exit.
9. **No full-frame PNG snapshots** per event. Face crops are still saved.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\download_models.py
```

The two model files are also committed in `models/`. Download the sample videos from [the challenge dataset folder](https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8) and place them in `data/`.

## Commands

```powershell
# Run one video
python run.py --source data\record_20250620_190324.mp4 --config config.json --out out\

# Scorecard
python eval.py --source data\record_20250620_190324.mp4 --config config.json --out out_eval\

# Compare with a saved baseline
python eval.py --source data\record_20250620_190324.mp4 --config config.json --out out_eval\ --baseline baseline.json

# Kill and restart test
python eval.py --source data\video_sample1.mp4 --config config.json --out out_kill\ --kill-after 3

# Unit tests
pytest
```

## Final config.json

```json
{
  "num_threads": 0,
  "reverify_s": 0.5,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

## Outputs

- `events.jsonl`: one JSON line per entry or exit event
- `events.log`: tracking, recognition, entry and exit log
- `visitors.db`: SQLite faces and events
- `logs/entries/...jpg`, `logs/exits/...jpg`: face crops
- `metrics.json`, `scorecard.json`: runtime and evaluator measurements

Sample output from one video is in `sample_output/`.

## Assumptions and limitations

- A recovered exit (after a kill) reuses the entry's time, bbox and crop, because the true last-seen time is lost with the process.
- Crash recovery was tested on one short video at several kill points.
- `reverify_s` and the gallery cap have not been confirmed against an official baseline's events. See `RESULTS.md`.
- Measured numbers are in `RESULTS.md`. No speedup is claimed beyond what is listed there.

## Model licences

- `w600k_mbf.onnx`: InsightFace pretrained model, non-commercial research use only; see https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: upstream YOLOv8-face licensing is GPL-3.0 / AGPL-3.0. Review before commercial use.

This project is a part of a hackathon run by https://katomaran.com
