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

## Scorecard: optimized version

Video: `record_20250620_190324.mp4` (1502 frames, 60.0 s, 25.03 fps)
Command: `python eval.py --source data\record_20250620_190324.mp4 --config config.json --out final_out\`

| Metric | Value |
|---|---:|
| FPS | 9.01 |
| Real-time multiple | 0.36x |
| Latency p50 / p95 / max (ms) | 883.2 / 1265.1 / 2275.8 |
| CPU seconds | 548.8 (3.26 cores busy on average) |
| Peak RAM | 307 MB |
| Memory growth during run | -33.0 MB |
| fps first tenth / last tenth | 7.2 / 9.1 |
| Events / visitors | 6 / 3 |
| Output check | PASS |

## Baseline comparison

**Status: pending.** The unmodified starter repository was not available on the test machine, so no
baseline scorecard has been measured and no speedup is claimed. Baseline columns are filled in only
from a real run of the original code.

| Metric | Original starter | Optimized | Change |
|---|---:|---:|---:|
| FPS | pending | 9.01 | pending |
| Latency p50 (ms) | pending | 883.2 | pending |
| Peak RAM (MB) | pending | 307 | pending |
| Events matched | — | pending | — |

## Effect of the prefetch queue (same machine, same 4K video, same code otherwise)

Video: `video_sample1.mp4` (3840x2160, 240 frames).

| Prefetch queue | Latency p50 | Peak RAM |
|---|---:|---:|
| 48 frames | 7,230 ms | 1,855 MB |
| 6 frames | about 600-850 ms | about 930-1,130 MB |

fps on this 8-second video varied from 7.3 to 11.5 between identical runs, so it is dominated by noise
and is not used to claim a speedup.

## Crash-recovery tests

`eval.py --kill-after S` on `video_sample1.mp4`. Each run kills the process right after a database write,
checks the output, then reruns into the same folder.

| Kill after | Result |
|---|---|
| 1 s (before the startup fix) | FAIL: database had no tables |
| 1 s, 2 s, 3 s, 4 s, 5 s (after the fix) | PASS |

Extra events in these runs are recovered exits for visits open at the kill, plus the replayed video.
This was tested on one video only.

## Changes made

- Detector ONNX session created once at startup instead of per call.
- Gallery capped at 8 embeddings per visitor with an in-place matrix; no per-add rebuild.
- Face embedding for a known track throttled to once per `reverify_s` seconds.
- Face crops cut lazily, only when an entry or exit event needs them.
- Crop written to `.part`, fsynced, renamed; order is crop, database commit, JSONL (fsynced), log.
- Startup repair of JSONL and log from the database; orphan crops and `.part` files removed.
- Database created in a temp file and renamed, so a kill at startup cannot leave an empty database.
- `recover_open_visits()` closes visits left open by a kill.
- Prefetch queue reduced from 48 to 6 frames.

## Limitations

- No official baseline comparison yet (see above).
- `reverify_s` and the gallery cap were not checked against baseline events.
- Recovered exits reuse the entry's time, crop and bbox, because the true last-seen time is lost on a kill.
- Crash recovery was tested on one short video.
- Tested on one 60-second video; longer-run behavior was not measured.
