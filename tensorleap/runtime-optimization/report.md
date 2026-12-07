# Runtime optimization — yolov5_visdrone

_2026-12-07 · offline + server smoke check · code-loader 1.0.201_

**Priority: memory first** — the default: memory wins conflicts with runtime, because a smaller footprint usually also makes the run faster. In conflicts, a memory fix could cost up to 15% runtime; a runtime fix was kept only if it did not grow memory. Each part leads with memory only when there is memory pressure.

## Part 1 — Offline: your integration's code

### Summary

Each sample's image was decoded, resized and letterboxed twice (input encoder and metadata), and every worker imported ultralytics, pandas, seaborn, scipy and matplotlib that evaluation never uses. Both are fixed losslessly (generation 37.6 → 23.5 ms/sample, expected runtime −11.6%; 0.73 → 0.67 GB per worker, start-up 2.0 → 1.35 s), and the loss now accepts batches; what limits runtime now is the model itself (74% on this CPU), then the single JPEG decode + INTER_AREA resize (~15 ms/sample).

- **No memory pressure** (memory status GREEN), so time leads this part.
- **Expected runtime:** 1115 s → 986 s (-12%) for 8,629 samples, 1,000 visualized, on this machine.
- **Memory per worker process:** 0.73 GB → 0.67 GB (status GREEN).
- **Model inference floor:** 85.096 ms per sample.
- **Changes kept:** 3 (1 correctness, 1 memory, 1 performance).

### Where the time goes

| block | before (per sample) | after (per sample) | share of the total (after) | × model floor |
|---|---|---|---|---|
| generation | 37.842 ms | 23.453 ms | 21% | 0.3× |
| inference | 85.379 ms | 84.585 ms | 74% | 1.0× |
| metrics | 5.176 ms | 5.162 ms | 5% | 0.1× |
| visualizers | 5.149 ms | 7.682 ms | 1% | 0.1× |
| start-up (once per worker) | 2.0 s | 1.3 s | 0% | - |
| **expected total** | 1115 s | 986 s | 100% |  |

Expected total = 8,629 samples × (generation + inference + metrics) + 1,000 visualized samples × visualizers + start-up, from mean costs on this machine; P50–P99 per component are in Appendix 1.

### Where the memory goes (user code, one worker process)

- Status: **GREEN**
  - footprint 0.67 GB per worker against a 36 GB budget (this machine's RAM); no out-of-memory symptom reported

|  | before | after |
|---|---|---|
| footprint (peak) | 0.73 GB | 0.67 GB |
| held: imports | 0.43 GB | 0.34 GB |
| held: preprocess result | -0.00 GB | 0.00 GB |
| preprocess peak above what it keeps | 0.00 GB | 0.00 GB |
| held: caches and growth over the samples | 0.23 GB | 0.26 GB |
| unattributed (allocator / native) | 0.49 GB | 0.41 GB |

- The peak is set during: samples.
- budget is this machine's RAM; the server's memory was not measured

### What we changed

| # | change | type | runtime | memory | outputs | commit |
|---|---|---|---|---|---|---|
| 1 | Loss accepts a batch | correctness · catalog D | none (correctness) | 0.74 → 0.72 GB (noise) | bit-identical | `1e1024a` |
| 2 | Heavy unused imports made lazy | memory · catalog M1 | -13.3% footprint, -0.7 s start-up per worker, runtime -1.0% | 0.73 → 0.63 GB per worker | bit-identical | `23cefb3` |
| 3 | One image decode per sample | performance · catalog A | -10.7% expected runtime | 0.63 → 0.67 GB per worker (+6.3%; the cache holds ≤ 2 decoded images ≈ 6 MB, the rest is within memory-pass noise) | bit-identical | `3e026eb` |

The problem, evidence, equivalence check and trade-offs of each change are in Appendix 1.

### Trade-offs taken

Where memory and runtime pulled in different directions, and what was decided.

| change | memory | runtime | decision |
|---|---|---|---|
| lazy heavy imports | -0.10 GB per worker | -1.0% expected; visualizers +2 ms per visualized sample | kept: memory first, total runtime lower |
| shared decode cache | +0.04 GB per worker (measured; ≈ 6 MB held by the cache) | -10.7% | kept: growth within the GREEN limit (10%) |

### Remaining bottlenecks, ranked

**1. model inference** — 74% of expected runtime (85 ms/sample on CPU, batch 1) · owner: irreducible

- Evidence: floor 85.1 ms/sample; no batch size is faster on this CPU. Next is the one JPEG decode + INTER_AREA resize in dataset[idx] (≈ 15 ms/sample, cv2.resize alone ≈ 10 ms), now paid by whichever of input encoder / metadata runs first.
- Why: The integration's own code is now 0.3x the model's inference per sample; only lossy changes (resize method, reduced decode) would cut the decode further.

**2. memory: imports (torch, torchvision, cv2, onnx, code-loader) + the PyTorch YOLOv5 model loaded at import for ComputeLoss** · owner: your integration

- Evidence: imports 0.34 GB of the 0.67 GB footprint

Also in your integration:

- requirements.txt (what the server installs) differs from the local venv: tensorflow==2.13.1 is pinned but never imported (it also caps numpy at 1.24.3 and pins typing-extensions 4.5.0), torch 2.1.2 / torchvision 0.16.2 / onnxruntime 1.18.1 vs local 2.1.0 / 0.16.0 / 1.19.2, code-loader unpinned (local 1.0.201), and leap.yaml asks for Python 3.9 while the venv is 3.10.
- The 'Confusion Matrix' metric is registered but not called in the integration test, so it was not profiled.
- gt_encoder loops over every row of the state in Python to find one index (0.12 ms/sample, minor).
- A full PyTorch YOLOv5 model (weights/yolov5s-visdrone.pt) is loaded at import in every worker only to give ComputeLoss its anchors and strides.

For Tensorleap:

- **model inference is 74% of expected runtime on CPU; on this CPU batching does not help** — evidence: floor: 85 ms/sample at batch 1, 86-131 ms/sample at batches 2-64 — impact: a GPU worker, with a larger batch now that the loss accepts batches, would shorten evaluation most

### Decisions for you

Options that would change outputs; none is applied without your consent.

| option | expected gain | what changes | decision |
|---|---|---|---|
| Fix image_sharpness: the metadata multiplies a uint8 image by 255 (wraps around, inverting it) and converts RGB with COLOR_BGR2GRAY | correct metadata; ≈ 1-2 ms/sample if computed on the contiguous uint8 image | image_sharpness values change for every sample | listed only (unattended run) |
| Resize with INTER_LINEAR instead of INTER_AREA (or decode large JPEGs with cv2.IMREAD_REDUCED_COLOR_2) | ≈ 8 ms/sample, about -8% expected runtime | model inputs change slightly; predictions, metrics and visualizations may differ | listed only (unattended run) |
| Remove the wall-clock time limit in non_max_suppression (metric, confusion matrix, bb_decoder) | deterministic metrics (correctness) | outputs change only on batches where the limit is hit today (later images silently get no detections) | listed only (unattended run) |

### Server check

A small smoke run on the Tensorleap server, to confirm the changed integration runs there: **FINISHED** (job `6b16f42ec3a0c6e9bfd7967a`, about 3 min (evaluate); push 6b16f318c3a0c6e9bfd7966e about 4 min). smoke subset: 50 samples per state, taken evenly across each state; batch 1 (fit recommendation: CPU floor knee). Server installed requirements.txt on Python 3.9.18 (torch 2.1.2, torchvision 0.16.2, onnxruntime 1.18.1, numpy 1.24.3, tensorflow 2.13.1); push tests of loss, metrics and visualizers passed; evaluate pods: restart count 0, no out-of-memory.

### Not verified

- Equivalence covers 16 snapshot samples per state plus the random checks named per change; metric branches for images with no ground truth or no predictions may not have run.
- The smoke run uses batch 1, so the loss's batch support was checked locally (fit, random check) but not on the server.

### Appendix 1 — offline details

**Environment**

|  |  |
|---|---|
| RAM (GB) | 36.0 |
| code-loader | 1.0.201 |
| cpu cores | 14 |
| model | onnxruntime on CPU |
| model inference floor | 85.096 ms per sample (mean, batch 1, onnxruntime on CPU) |
| notes | Offline numbers on a 14-core Apple Silicon laptop, CPU onnxruntime; the machine had other load (RAM < 20% free at start). |
| platform | darwin-arm64 |
| recommended batch size | 1 (model resident 0.79 GB, +113.7 MB per sample in a batch) |
| server | local k3d (http://localhost:4589) |

**Component timings** (after the changes; per sample, and per call for the percentiles)

| block | component | mean/sample | P50/call | P90/call | P95/call | P99/call |
|---|---|---|---|---|---|---|
| generation | `metadata` | 21.855 ms | 20.850 ms | 29.060 ms | 35.114 ms | 38.232 ms |
| generation | `image` | 1.338 ms | 1.288 ms | 1.617 ms | 1.715 ms | 2.340 ms |
| generation | other (1, each under 1% of the block) | 0.122 ms | - | - | - | - |
| visualizers | `image_visualizer` | 3.402 ms | 2.861 ms | 5.822 ms | 6.064 ms | 8.234 ms |
| visualizers | `bb_decoder` | 2.891 ms | 2.569 ms | 3.862 ms | 5.839 ms | 7.725 ms |
| visualizers | `bb_gt_decoder` | 1.079 ms | 1.019 ms | 1.239 ms | 1.352 ms | 1.743 ms |
| metrics | `yolov5_loss` | 3.467 ms | 3.419 ms | 4.052 ms | 4.289 ms | 4.656 ms |
| metrics | `per_sample_metrics` | 1.695 ms | 1.536 ms | 2.435 ms | 2.752 ms | 3.910 ms |

**Each change in detail**

1. **Loss accepts a batch**

- **Problem:** yolov5_loss squeezed axis 0 and let ComputeLoss sum the batch into one value, so every batch above 1 raised (fit: ValueError on a batch of 2).
- **Type:** correctness · catalog D
- **Change:** The loss scores each sample of the batch on its own and returns one value per sample.
- **Evidence:** tl_perf fit exit 13: loss:yolov5_loss fails on a batch of 2.
- **Equivalence:** bit-identical at batch 1: 1536 values (tl_perf compare, exit 9 = no runtime gain; kept as a correctness fix). Own check: 24 random samples, batches 1/3/8, float32 and float16 inputs: equal to the old loss run one sample at a time.
- **Runtime:** fails for batch > 1 → batch support ok (fit exit 0) (none (correctness))
- **Memory:** 0.74 → 0.72 GB (noise)
- **Trade-offs:** none measured
- **Commit:** `1e1024a`

2. **Heavy unused imports made lazy**

- **Problem:** Every worker imported ultralytics (only for box_iou), and the vendored yolov5 utils imported pandas, seaborn (with scipy) and matplotlib at module level; evaluation runs none of their code.
- **Type:** memory · catalog M1
- **Change:** box_iou from yolov5's own utils.metrics (bit-identical); pandas, seaborn, matplotlib and pyplot imported on first use in the vendored utils (same font/Agg setup then); code-loader's visualize imported inside the integration test.
- **Evidence:** profile M1: pandas, seaborn, matplotlib imported but never run; ultralytics run only in the metrics. Removing ultralytics alone saved nothing (run 004: shared dependencies stayed loaded); with the plotting libraries lazy too, none of them is imported by a worker.
- **Equivalence:** bit-identical: 1536 values (tl_perf compare --objective memory exit 0). Own check: ultralytics vs yolov5 box_iou on 20,000 random box-set pairs, 0 mismatches.
- **Runtime:** 0.73 GB per worker, start-up 2.02 s → 0.63 GB per worker, start-up 1.31 s (-13.3% footprint, -0.7 s start-up per worker, runtime -1.0%)
- **Memory:** 0.73 → 0.63 GB per worker
- **Trade-offs:** visualizers 5.1 → 7.0 ms per visualized sample in the fresh visualizer process (see trade-offs)
- **Commit:** `23cefb3`

3. **One image decode per sample**

- **Problem:** The input encoder and the metadata both called dataset[idx], which reads the JPEG, resizes it (INTER_AREA) and letterboxes it.
- **Type:** performance · catalog A
- **Change:** Both read from a 2-entry cache keyed by the image file (Tensorleap runs a sample's encoders and metadata in one process); the cached tensors are never modified.
- **Evidence:** __getitem__ ran 2.0x per sample (34.4 ms/sample); each image file was read 2x per sample, in both processing orders.
- **Equivalence:** bit-identical: 1536 values (tl_perf compare exit 0). Own check against the original functions: 450 random samples, random call orders, 1,086 calls, 0 mismatches.
- **Runtime:** 37.6 ms/sample generation → 23.5 ms/sample generation (-10.7% expected runtime)
- **Memory:** 0.63 → 0.67 GB per worker (+6.3%; the cache holds ≤ 2 decoded images ≈ 6 MB, the rest is within memory-pass noise)
- **Trade-offs:** none measured
- **Commit:** `3e026eb`

## Part 2 — Online diagnostics: not run

The online diagnostics run on the Tensorleap server only with your approval, and were not run. They measure where the time and memory go there: what sets the pace of each phase, the root causes, and whether the server's settings fit the run.

_Run files, in `tensorleap/runtime-optimization/`: `preflight.json` · `floor.json` · `fit.json` · `static.json` · `baseline/` · `runs/` · `score.json` · `compare.json` · `optimization-log.md`._
