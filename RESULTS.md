# Results

## Test environment

| Item | Value |
|---|---|
| CPU | 11th Gen Intel Core i3-1115G4 @ 3.00 GHz (2 cores, 4 logical cores) |
| GPU | None (CPU-only run) |
| RAM | 7,991 MB |
| OS | Windows 11 Home Single Language |
| Python | 3.12.5 |
| ONNX Runtime | 1.31.1 |
| Config | `config.json` as committed (`reverify_s` 0.5, `detection_frame_skip` 2, `det_input_size` 640) |

## Important: the baseline is reconstructed

The unmodified starter repository was not available on the test machine. The baseline was **reconstructed** by
`scripts/make_baseline.py`: a copy of this project with the known slow behaviours restored (ONNX session created on
every detection, uncapped gallery, 48-frame prefetch queue, eager crops, re-embedding on every cycle). It is not the
official starter, and its numbers may differ from the official one on other machines.

## Baseline vs optimized

Video: `record_20250620_190324.mp4` (1502 frames, 60.0 s, 25.03 fps). Same machine, same video, same evaluator.
Raw scorecards are in `scorecards/`.

| Metric | Reconstructed baseline (2 runs) | Optimized (2 runs) |
|---|---:|---:|
| FPS | 4.68, 6.19 | 10.83, 9.54 |
| Real-time multiple | 0.19x, 0.25x | 0.43x, 0.38x |
| Latency p50 (ms) | 11,811, 8,676 | 789, 834 |
| Latency p95 (ms) | 13,531, 10,823 | 1,039, 1,177 |
| Peak RAM (MB) | 777, 825 | 362, 363 |
| CPU seconds | 604, 463 | 495, 541 |
| Events / visitors | 6 / 3 | 6 / 3 |
| Baseline events matched | n/a | 6 of 6 (within 0.25 s), output unchanged |
| Output check | PASS | PASS |

**Speedup:** about 1.5x to 2.3x (pairwise), about 1.75x using the optimized median (9.54 fps) over the baseline mean
(5.44 fps). The baseline varied by about 30% between its two runs, so no single figure is exact.

Other optimized runs of the same video: 9.54, 9.01 and 8.31 fps. One further run measured 3.74 fps with 1,321 CPU-seconds
(more than twice the normal CPU time for the same work). That run happened after back-to-back heavy runs, the
laptop was throttling, and it is excluded from the comparison above.

Notes on reading the table:
- **CPU seconds are about equal.** The baseline reloads the model on every detection and keeps only about 1.9 cores busy, so
  the gain is wall-clock speed, not less total CPU work.
- **Latency is mostly queue depth.** The prefetch queue went from 48 frames to 6, so frames wait less before processing.
- **Memory** is lower mainly because of the smaller queue.

## Prefetch queue on a 4K video

Video: `video_sample1.mp4` (3840x2160, 240 frames).

| Prefetch queue | Latency p50 | Peak RAM |
|---|---:|---:|
| 48 frames | 7,230 ms | 1,855 MB |
| 6 frames | about 600 to 850 ms | about 930 to 1,130 MB |

fps on this 8-second video varied from 7.3 to 11.5 between identical runs, so it is not used to claim a speedup.

## Crash-recovery tests

`eval.py --kill-after S` on `video_sample1.mp4`: the process is killed right after a database write, the output is
checked, then the run resumes into the same folder.

| Kill after | Result |
|---|---|
| 1 s (before the startup fix) | FAIL: database had no tables |
| 1 s, 2 s, 3 s, 4 s, 5 s (after the fix) | PASS |

Extra events in these runs are recovered exits for visits open at the kill, plus the replayed video.

## Changes made

- Detector ONNX session created once at startup instead of per call.
- Gallery capped at 8 embeddings per visitor, stored in one matrix with no rebuild on every add.
- Face embedding for a known track throttled to once per `reverify_s` seconds.
- Face crops cut lazily, only when an entry or exit event needs them.
- Crop written to `.part`, fsynced, renamed; order is crop, database commit, JSONL (fsynced), log.
- Startup repair of JSONL and log from the database; orphan crops and `.part` files removed.
- Database created in a temp file and renamed, so a kill at startup cannot leave an empty database.
- `recover_open_visits()` closes visits left open by a kill.
- Prefetch queue reduced from 48 to 6 frames.

## Limitations

- The baseline is reconstructed (see above), not the official starter.
- Speed was compared on one 60-second video with two runs each; event matching on that video covers only 6 events and 3 visitors.
- Visitor counts were not checked against labels; `eval.py` checks consistency, not ground truth.
- Recovered exits (after a kill) reuse the entry's time, bbox and crop, because the true last-seen time is lost on a kill.
- Crash recovery was tested on one short video.
- Absolute speed is still below real time (0.38x to 0.43x) on this CPU.