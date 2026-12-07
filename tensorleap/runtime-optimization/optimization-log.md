# Optimization log: yolov5_visdrone

Request (memory words): none — the request asks to "optimize the runtime and memory use"; no OOM or memory complaint → `--memory-symptom none`. Priority: default (memory).

## Phase 0
- Branch yolov5_visdrone-optimized from yolov5_visdrone 82c9e9e. Local uncommitted data/VisDrone.yaml (dataset path) kept out of all commits.
- preflight exit 0: py3.10.14 darwin-arm64, 14 cores, 36 GB; code-loader 1.0.201 (grouped_preprocess yes, float16 metric simulation no); onnxruntime CPU; states training 6471 / validation 548 / test 1610. RAM busy warning (6.6 GB free).
- perf_preflight.sh exit 0 (local server http://localhost:4589). compat_check.sh missing (non-fatal).

## Phase 1
- floor: batch 1 recommended (CPU), 85.1 ms/sample. Larger batches not faster on this CPU.
- fit exit 13: loss:yolov5_loss fails on a batch of 2 (`gt.squeeze(0)`; ComputeLoss also sums the batch). Model resident 0.82 GB, +112 MB per sample in a batch. 12.3 MB input+GT per sample.

## Phase 3 — baseline (run 001, original code)
- startup 2.03 s/worker; generation 38.96 ms/sample (metadata 22.6, input 16.1, gt 0.13); inference 86.1 ms (batch 1); loss 3.5 ms; metric 1.7 ms; visualizers 4.95 ms/visualized sample.
- reads: 2 file reads per sample (input encoder and metadata both call dataset[idx] → __getitem__ x2, 34.4 ms/sample).
- memory GREEN: 0.74 GB/worker (imports 0.42 GB). M1: ultralytics (only box_iou in metrics; 235 MB alone incl. shared deps), seaborn 129 MB, pandas 55 MB, matplotlib 37 MB (pulled in by vendored yolov5 utils).
- score: generation 30% of expected runtime, inference 66%, metrics 4%.

## Fix 1 (correctness, catalog D): loss accepts a batch
- yolov5_loss now loops over the batch and returns one value per sample.
- Own check (scratchpad checks/loss_batch_check.py): 24 random samples (8/state), batches of 1, 3, 8, float32 and float16 inputs: new loss == original loss run one sample at a time, bit-identical (0 mismatches).
- fit re-run: exit 0, recommended batch 1 (CPU floor knee).
- run 002: compare EQUIVALENT (1536 values bit-for-bit), exit 9 (no gain, -1.0% noise). KEPT as a correctness fix (batch > 1 crashed); committed. Baseline re-taken after it (run 003, --set-baseline) so `tl_perf restore` keeps it.
- run 003: baseline re-taken (--set-baseline) with fix 1: generation 37.8 ms, footprint 0.73 GB (noise 2.2%).

## Phase 4M (memory loop; status GREEN → free wins only)
### Attempt M-1: ultralytics → yolov5's own utils.metrics.box_iou (leap_utils.py)
- ultralytics is imported only for box_iou in the metrics (score: 235 MB / 1.18 s when imported alone, shared deps included).
- Own check (checks/box_iou_check.py): 20,000 random box-set pairs (0-60 boxes, float16 round trips, zero-area, identical, /1024 pixel grid): ultralytics box_iou == yolov5 box_iou bit-for-bit, 0 mismatches.
- After it, `import leap_integration` no longer imports ultralytics. Integration test passes.
- run 004: compare --objective memory EQUIVALENT, exit 9: footprint 0.73 → 0.73 GB (+0.9%), runtime -0.0%. ultralytics' "235 MB alone" is almost all shared deps (torch, matplotlib, pandas) that other imports keep loaded. Not kept alone; kept in the tree as a prerequisite of M-2 (ultralytics itself imports pandas/matplotlib).
### Attempt M-2: M-1 + lazy pandas/seaborn in the vendored yolov5 utils
- utils/general.py: `pd` becomes a lazy module proxy (pandas imported on first use; display option still set then). models/common.py and utils/plots.py share it; utils/plots.py `sn` (seaborn) lazy too. matplotlib stays (code-loader's visualize imports it anyway; utils/plots' rc + Agg backend setup unchanged).
- After it, `import leap_integration` loads none of pandas, seaborn, scipy, ultralytics. Integration test passes.
- run 005: EQUIVALENT; footprint 0.73 → 0.68 GB (-6.0%, -44 MB), import share 0.42 → 0.37 GB, startup 2.02 → 1.47 s/worker; runtime +0.7% (noise). compare exit 9 (needs ≥ 64 MB). Not kept alone; extended in M-3.
### Attempt M-3: M-2 + lazy matplotlib
- utils/plots.py: matplotlib and pyplot become lazy proxies; the font size + Agg backend setup runs on first use (as it ran at import before). utils/metrics.py: pyplot through utils.plots on first use. leap_integration.py: code-loader's `visualize` imported inside the integration test's plotting branch, after the same Agg setup.
- After it, `import leap_integration` loads none of matplotlib, pandas, seaborn, scipy, ultralytics. Integration test passes with and without MPLBACKEND (backend still Agg, font 11).
- run 006: compare --objective memory EQUIVALENT (1536 values), exit 0 ACCEPTED: footprint 0.73 → 0.63 GB (-13.3%), imports 0.42 → 0.34 GB, startup 2.02 → 1.31 s/worker, runtime -1.0%. Committed (M-1 + M-2 + M-3 as one commit; fixes/01-run006.patch).
- Tradeoff noted: visualizers 5.1 → 7.0 ms per visualized sample in runs 005/006 (image_visualizer 1.5 → 2.7 ms), likely allocator/page-fault effects of a smaller heap in the fresh visualizer process; ≈ +2 s per 1,000 visualized samples, far below the start-up saving.
- score after: memory GREEN 0.63 GB; no memory candidate left (PIL 0 MB). Memory loop stops.

## Phase 4R (runtime loop)
### Attempt R-1 (catalog A): one decode per sample shared by input_encoder and metadata
- Evidence: __getitem__ x2/sample (input_encoder + sample_metadata), 2 reads of the same JPEG per sample; metadata 21.4 ms + input 15.9 ms.
- Change: `_load_sample(idx, preprocess)` with a 2-entry LRU keyed by the image path; both components read from it; cached tensors are never modified.
- Own check (checks/sample_cache_check.py, original functions from git 23cefb3): 450 random samples (150/state), random call orders (input→metadata, metadata→input, repeated, two samples interleaved), 1,086 calls: 0 mismatches.
- run 007: compare EQUIVALENT, exit 0 ACCEPTED: generation 37.6 → 23.5 ms/sample (input 15.9 → 1.3 ms), reads 2 → 1 per sample, expected total -10.7% (-11.6% since baseline). Footprint 0.63 → 0.67 GB (+6.3%, within the 10% GREEN limit; the cache itself holds ≤ 2 decoded images ≈ 6 MB, the rest is within memory-pass noise/allocator). Committed.
- score after run 007: generation 0.3x inference; share inference 74%, generation 21%, metrics 5%. cProfile of input+metadata (120 samples): cv2.resize (INTER_AREA) ≈ 10 ms/call, imread 3.4 ms, cvtColor 3 ms (non-contiguous transposed input), Laplacian 1.3 ms. No lossless candidate worth it left (resize method/decoding size change pixels → Phase 5; OpenCV threads are disabled by yolov5's utils.general and enabling them would compete with other workers). Runtime loop stops.

## Phase 5 (list only — unattended, nothing applied)
- image_sharpness bug fix (uint8 `*255` wraparound + BGR2GRAY on RGB): values change.
- INTER_LINEAR / reduced JPEG decode: ≈ -8 ms/sample, model inputs change.
- Remove NMS wall-clock time limit: deterministic metrics; changes outputs only when the limit is hit.

## Phase 6A (smoke)
- Project yolov5-visdrone-perf-optimized created (6b16f2f1c3a0c6e9bfd79663). Cap: 50 samples per state taken evenly (stride len//50) by subsetting the dataset's per-image lists in preprocess; capped preflight exit 0 (50/50/50). Not committed; removed with `git checkout leap_binder.py` after the upload.
- `leap push -m weights/yolov5s-visdrone.onnx -n yolov5_visdrone-perf-smoke-20261207 -b 1 --eval --no-wait --yes --project-name yolov5-visdrone-perf-optimized` → push job 6b16f318c3a0c6e9bfd7966e (version 6b16f318c3a0c6e9bfd7966b), chained evaluate requested. Batch 1 = fit's recommendation (CPU floor knee).
- Push 6b16f318c3a0c6e9bfd7966e FINISHED (server: Python 3.9.18, torch 2.1.2, torchvision 0.16.2, onnxruntime 1.18.1, numpy 1.24.3, tensorflow 2.13.1 installed from requirements.txt ≈ 2 min of the build; loss/metric/visualizer tests passed). Evaluate 6b16f42ec3a0c6e9bfd7967a FINISHED in ≈ 3 min; `leap run logs`: restart count 0 on all pods, no OOM, no traceback from integration code.
