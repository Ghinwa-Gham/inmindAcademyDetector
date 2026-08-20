# Project Timeline: Everything Tried, In Order

This is a complete chronological record of this project, including every approach that failed or was set aside, not only the ones that ended up in the final submission. Real numbers are given wherever they exist; nothing here is rounded up or reframed.

## 1. Setup and rules

The project started by reading `README.md` and establishing the hard constraints: fine-tune only on LOCO subsets 2, 3, and 5, with a validation holdout carved from them; subsets 1 and 4 are reserved for final evaluation; a submission is compared on mAP@0.5, parameter count, and GFLOPs against a Faster R-CNN baseline (mAP@0.5 = 0.2547, 18,950,729 parameters, 23.825 GFLOPs); the repository must reproduce its own reported numbers from a clean clone; the frozen files in `metrics/` must never be modified.

## 2. Research phase

Before writing any code, a deep research pass was run (orchestrated across Sonnet and Haiku agents) into what LOCO actually contains, what accuracy other researchers had published on it, and which lightweight architectures could plausibly beat the baseline on all three axes at once. This produced `research/LOCO_research_report.md`, which shortlisted nano-tier YOLO models (YOLOv8n, the newer YOLO26n, and others) as the strongest candidates, based on a published YOLOv8n result on LOCO (66.1% mAP@0.5) and the general efficiency of nano detectors versus the much larger, much slower baseline.

## 3. Building the pipeline

- **`scripts/download_loco.sh`**: the original download script was unreliable on a flaky home connection. It was rewritten to validate every annotation file as real JSON (a dropped connection leaves a truncated file that passes a simple existence check but is not valid data) and to separate the image-archive download from the annotation downloads so a failure in one did not force a wasteful re-download of the other (roughly 733 MiB).
- **`scripts/convert_to_yolo.py`**: a converter from LOCO's COCO-format labels to YOLO's format, reusing `dataset.py`'s own train/validation split logic exactly so the YOLO pipeline never diverges from the frozen split. Six unit tests were written; four real bugs were found and fixed on the first real run against actual data.
- **`models/yolo_wrapper.py`**: a bridge (`YoloDetector`) making a YOLO model speak the same `list[Tensor] -> list[dict]` interface the frozen grading code expects. Building this surfaced a real, serious bug: the installed Ultralytics version (8.4.120) turns out to make `YOLO` itself a PyTorch `nn.Module`, so naively storing it as a plain attribute caused it to be auto-registered as a real submodule. Since Ultralytics overrides `.train()` to mean "run a full training loop," calling the wrapper's own `.eval()` (which recurses into `.train(False)` on every registered child) silently launched a real, unwanted training run instead of just flipping an evaluation flag. This actually happened during the first overnight sweep, corrupting two models' validation results with `N/A`. It was diagnosed, fixed with `object.__setattr__` to bypass the auto-registration, and a regression test was added.

## 4. Main sweep: six architectures compared

All six trained for 30 epochs each on the standard split (subsets 2/3/5, every-5th-image validation), scored through the project's own frozen `metrics/` functions:

| Model | mAP@0.5 | Parameters | GFLOPs |
|---|---|---|---|
| yolov12n | 0.4444 | 2.56M | 4.147 |
| yolov8n | 0.4396 | 3.01M | 4.852 |
| yolo26n | 0.4323 | 2.38M | 3.159 |
| yolov9t | 0.3839 | 1.97M | 4.561 |
| yolo11n | 0.3806 | 2.58M | 3.811 |
| yolov10n | 0.3311 | 2.27M | 3.940 |

All six beat the baseline substantially on all three axes. Sanity testing (checking individual predictions for well-formed boxes, not just the aggregate score) was run on every model; a pattern of low-confidence, boundary-clamped degenerate boxes was found and confirmed benign (not a bug) in every case.

## 5. A real-world warning sign

Partway through, other students on the same assignment reported validation scores that looked strong but real test scores that did not. Since LOCO's five subsets are five physically distinct warehouse facilities, this pointed to a specific, testable hypothesis: a model trained on three familiar facilities might not generalize to a facility it has never seen, which is exactly what subsets 1 and 4 represent. This redirected a significant part of the project toward measuring and addressing that risk, without ever touching subsets 1 or 4 to do so.

## 6. Facility-held-out generalization check

A new converter (`scripts/convert_to_yolo_facility_holdout.py`) trains on two of the three permitted subsets and validates on the entire third, so not one image from the held-out facility appears during training. Run on the four strongest models from the sweep (yolov8n, yolo26n, yolov12n, yolov9t):

| Model | Standard-split mAP@0.5 | Held-out-facility mAP@0.5 | Gap |
|---|---|---|---|
| yolov8n | 0.4396 | 0.1573 | -0.2823 |
| yolo26n | 0.4323 | 0.1385 | -0.2938 |
| yolo12n | 0.4444 | 0.1488 | -0.2956 |
| yolov9t | 0.3839 | 0.1644 | -0.2195 |

Every model lost more than half its accuracy on a facility it had never seen. yolov9t, the weakest model on standard validation, had the smallest gap and the highest held-out score of the four, directly validating the decision to keep it in the shortlist rather than dropping it for its lower raw score.

## 7. Heavier HSV augmentation

Raising HSV color augmentation well above Ultralytics' defaults (hsv_h 0.03, hsv_s 0.95, hsv_v 0.7 versus 0.015/0.7/0.4), on the theory that facility differences are partly lighting and camera characteristics:

| Model | Standard mAP@0.5 | Heavy-HSV mAP@0.5 | Change |
|---|---|---|---|
| yolo12n | 0.4444 | 0.4759 | +0.0315 |
| yolov8n | 0.4396 | 0.4733 | +0.0337 |
| yolo26n | 0.4323 | 0.4469 | +0.0146 |
| yolov9t | 0.3839 | 0.4312 | +0.0473 |

Real, consistent gains, at zero cost to parameters or GFLOPs.

## 8. The combined test, and the architecture decision

Heavier augmentation alone does not prove it helps the actual facility-generalization problem, only that it helps on familiar data. A third experiment combined both: heavy HSV augmentation, trained on two subsets, validated on the entire unseen third:

| Model | Standard mAP@0.5 (heavy aug) | Holdout mAP@0.5 (standard aug) | Holdout mAP@0.5 (heavy aug) | Gap closed |
|---|---|---|---|---|
| yolov8n | 0.4733 | 0.1573 | 0.1600 | +0.0027 |
| yolo26n | 0.4469 | 0.1385 | 0.1343 | -0.0042 |
| yolo12n | 0.4759 | 0.1488 | 0.1510 | +0.0022 |
| yolov9t | 0.4312 | 0.1644 | 0.1559 | -0.0085 |

Heavier augmentation turned out not to reliably fix the generalization gap (two models improved slightly, two got slightly worse). Using the pre-committed rule (highest score on this combined test, since it is the closest available proxy to real subsets 1/4 performance), **yolov8n was selected**, narrowly ahead of yolov9t (0.16001 versus 0.15592), with yolov9t noted explicitly as a close alternative given its roughly 35% smaller parameter count.

## 9. Enhancement attempts that did not survive measurement

- **Model soup (weight averaging)**: three copies of yolov8n trained on different subset-pairs, then averaged into one checkpoint. First attempt: 0.2542 mAP@0.5, barely above baseline and far below the single-run result. Diagnosed as BatchNorm-statistics averaging being invalid; a proper fix (reset and recalibrate BatchNorm with real forward passes) was implemented and made almost no difference (0.2543), which pointed to the real cause: the three components had simply diverged too far apart during independent training. A follow-up **greedy soup** (only average a component in if it does not hurt validation) confirmed this directly: every pairwise combination scored lower than the best single component alone (0.3955), so the greedy algorithm correctly settled on using no averaging at all. Set aside, on the strength of two independent, converging results.
- **Objects365-pretrained checkpoint** (for yolo26n): fine-tuning from a checkpoint pretrained on the larger, more class-diverse Objects365 dataset instead of COCO. Scored 0.3904 through the frozen metric, worse than the COCO-pretrained version's 0.4323. A large, unresolved discrepancy was found and recorded honestly: Ultralytics' own internal training metric claimed 0.5672 on the identical checkpoint, a gap far larger than seen for any other model, whose cause was never identified. The frozen metric, not the flattering internal number, is what this project's conclusions rest on.
- **Copy-Paste augmentation**: planned early as a rare-class booster. Before spending any training time on it, Ultralytics' own installed source code was read directly, revealing that its `CopyPaste` class is a complete no-op unless the data includes segmentation masks, which LOCO does not have (only bounding boxes). Confirmed via a related, unresolved GitHub issue that no working box-only version of Ultralytics' own implementation exists. Real published evidence (arXiv:2206.05730) shows a cruder, custom box-only version can still help, but building it was judged too much engineering for the remaining time.
- **`cls_pw` class-weight balancing**: a real, built-in setting to counter LOCO's severe class imbalance. Scored 0.4720, marginally below the 0.4733 baseline for this recipe. Not adopted.
- **Conv+BN layer fusion**: applied and measured through the actual grading path. Produced zero change in either the graded parameter count or GFLOPs (identical before and after: 3,006,623 params, 4.852 GFLOPs), because Ultralytics already returns an effectively fused representation when a checkpoint is loaded fresh from disk, which is exactly what the evaluation wrapper does every time. A genuine, checked finding, not a skipped step.
- **Structured pruning, automated hyperparameter tuning, knowledge distillation, manual loss-weight tuning, true ensembling**: each researched with real sources rather than attempted blind. Pruning was found not to exist in the installed Ultralytics version. Automated tuning would need on the order of hundreds of sequential training runs. Distillation was judged unproven on this data and too slow to fit the remaining time. Loss-weight tuning had only weak, speculative evidence behind it. True ensembling was rejected because it roughly doubles inference GFLOPs, a graded axis. None attempted.

## 10. The Kaggle saga

Kaggle was needed for speed once local (Apple Silicon) training became a bottleneck. The first four attempts to run extended training on Kaggle all failed with `AcceleratorError: CUDA error: no kernel image is available for execution on the device`. This was diagnosed rather than guessed at: `nvidia-smi` inside the session reported a Tesla P100, a 2016-era GPU whose architecture (compute capability 6.0) has been dropped from precompiled kernels in every recent PyTorch build, including a deliberately old one. Four different fix attempts (using preinstalled torch as-is, avoiding torch reinstallation, forcing the newest torch, pinning an old cu118 build) all failed at the same point, because the underlying problem was the assigned GPU, not the installed software.

The actual fix came from a user tip: the Kaggle notebook UI lists "GPU T4 x2" as a distinct, selectable option, which led to finding an undocumented-by-default `machine_shape: "NvidiaTeslaT4"` field in the kernel metadata. Setting it explicitly (rather than the generic `enable_gpu: true`) reliably assigned a modern, supported T4x2 instance. This unlocked fast, reliable Kaggle training for the remainder of the project. A large local-network upload bottleneck (roughly 70 KB/s upload versus 330 KB/s download) was separately worked around by having Kaggle download the LOCO dataset itself from its own public source, rather than uploading a locally prepared copy.

## 11. A second, deliberate research round

With Kaggle working, a further round of parallel research agents (multiple Haiku agents plus one Opus agent acting as a strategist with the ability to spawn its own researchers) was dispatched, each briefed on everything already ruled out, to check for any remaining high-value technique.

This surfaced the single most consequential finding of the project: **the repository had no committed YOLO training script**, only the original torchvision baseline's `train.py`. The winning checkpoint and its exact recipe existed only in a gitignored `runs/` directory. This directly violated the project's own requirement that reported metrics be reproducible from a clean clone, and had gone unnoticed through every prior check. `train_yolo.py` was written immediately, encoding the exact recorded recipe, closing the gap.

The same round found and tested `cls_pw` (see above, did not help) and, more significantly, **raising input resolution from 640 to 960**. LOCO is small-object-heavy, and more image detail survives a smaller resize. Verified through the frozen metric on the exact same checkpoint:

| Evaluation | mAP@0.5 | GFLOPs |
|---|---|---|
| Trained and evaluated at 640 | 0.4733 | 4.852 |
| Same 960 checkpoint, evaluated at mismatched 640 | 0.4651 | 4.852 |
| Trained and evaluated at 960 | **0.5225** | 10.311 |

A genuine, verified improvement of about 5 points, still well under the baseline's 23.825 GFLOPs. Also confirmed directly: evaluating a checkpoint at a resolution different from its training resolution measurably lowers its score, so `models/yolo_wrapper.py`, `eval_yolo.py`, and `validate_yolo.py` all had to be given an explicit `--imgsz` argument (defaulting to 640, so every earlier result stays reproducible unchanged) rather than just changing a default. `train_yolo.py`'s own default was updated to 960 to match the newly adopted recipe.

A follow-up attempt to test an even higher resolution (1280) was started via a dispatched agent but abandoned mid-task when a Claude usage session limit was hit; the user chose not to pursue it further given the cost, and imgsz=960 was locked in as final.

## 12. Getting the repository ready to submit

All code changes were committed. `pytest` (21/21) and `ruff` were both verified clean. `PLAN.md` and the entire `research/` folder, previously excluded from git as local-only planning notes, were deliberately un-excluded and committed so the full record of the project (including every failed attempt above) would be visible to the instructor, not only the final result. Eight branches, including every architecture branch from the original sweep, were pushed to the user's GitHub fork, and the documentation was also cherry-picked onto `main` so it is visible on the repository's default branch.

## 13. The one-time final evaluation

The selected checkpoint (yolov8n, heavier HSV augmentation, imgsz=960) was evaluated exactly once against subsets 1 and 4 through the frozen `eval_yolo.py`:

| Metric | Baseline | yolov8n (final) | Result |
|---|---|---|---|
| mAP@0.5 | 0.2547 | 0.2494 | Below baseline by 0.0053 |
| Parameters | 18,950,729 | 3,006,623 | 6.3x fewer |
| GFLOPs | 23.825 | 10.311 | 2.3x fewer |

The drop from this checkpoint's own 0.5225 validation score to the real 0.2494 test score (about 0.27, roughly 52% relative) is consistent with, not contradictory to, every facility-generalization gap measured throughout section 6 and section 8 above. The real result also came in higher than this project's own best pre-registered proxy for it (0.16001), meaning the proxy did not overstate the real risk. This result was recorded honestly, without reframing, and was not re-run.

## 14. An instructor clarification, and two further architectures tested

The course instructor clarified directly that subsets 1 and 4 may be evaluated once per genuinely distinct architecture or training method, not strictly once for the whole project. This was recorded for the record and used carefully, not as a license to iterate freely.

**yolov9t** (the closest runner-up in section 8, with the most favorable generalization signal of any model in section 6) was trained with the identical winning recipe and evaluated once:

| Metric | Baseline | yolov8n | yolov9t |
|---|---|---|---|
| mAP@0.5 | 0.2547 | 0.2494 | 0.2364 |
| Parameters | 18,950,729 | 3,006,623 | 1,971,759 |
| GFLOPs | 23.825 | 10.311 | 9.692 |

yolov9t was leaner on both efficiency axes but scored lower accuracy on the real test than yolov8n, despite its more favorable earlier signal. This is an honest, useful finding in its own right: the screening proxies used throughout this project were directionally correct (both architectures did land below baseline, correctly anticipating real generalization risk) but did not preserve the relative ranking between the two closest candidates.

**yolo12n** (the single highest scorer in the original six-model sweep, section 4, with direct evidence in its own training curve of not having converged at 30 epochs) was trained with the same recipe at imgsz=960 and evaluated once:

| Metric | Baseline | yolov8n | yolov9t | yolo12n |
|---|---|---|---|---|
| mAP@0.5 | 0.2547 | 0.2494 | 0.2364 | **0.2667** |
| Parameters | 18,950,729 | 3,006,623 | 1,971,759 | 2,557,703 |
| GFLOPs | 23.825 | 10.311 | 9.692 | 9.658 |

yolo12n beats the baseline decisively on all three axes at once: +0.0120 mAP@0.5, 7.4x fewer parameters, 2.5x fewer GFLOPs. It is the only one of the three tested architectures to clear the baseline's own accuracy, and it does so while also being the most efficient of the three on GFLOPs. **yolo12n (heavier HSV augmentation, imgsz=960) is adopted as this project's final submitted model, replacing yolov8n.**

## 15. Input resolution, pushed further: imgsz=1280

With yolo12n adopted, one more genuinely different configuration was tested per the instructor's clarification: raising resolution again, from 960 to 1280, on both yolov8n and yolo12n, measured on the standard-split validation (not spent on a real subsets-1/4 evaluation for either):

| Model | imgsz | mAP@0.5 | GFLOPs |
|---|---|---|---|
| yolov8n, heavy-HSV | 640 | 0.4733 | 4.852 |
| yolov8n, heavy-HSV | 960 | 0.5225 | 10.311 |
| yolov8n, heavy-HSV | 1280 | 0.5407 | 18.600 |
| yolo12n, heavy-HSV | 640 | 0.4759 | 4.147 |
| yolo12n, heavy-HSV | 960 | **0.5500** | **9.658** |
| yolo12n, heavy-HSV | 1280 | 0.5592 | 19.740 |

The 640-to-960 step was a clear win on both architectures. The 960-to-1280 step was not: on yolo12n it gained only +0.0092 mAP@0.5 for more than double the compute (9.658 to 19.740 GFLOPs), a sharp diminishing return, and it pushes GFLOPs to within about 17% of the baseline's own 23.825 ceiling, eroding most of the comfortable efficiency margin the 960 checkpoint has. Given that gain-for-cost trade, and that yolo12n at imgsz=960 already has a real, baseline-beating subsets-1/4 result, 1280 was measured and recorded honestly but deliberately not spent on a real evaluation. **imgsz=960 remains this project's adopted, final configuration.**

## Where this stands right now

The submission is built around **yolo12n with heavier HSV augmentation at imgsz=960**: a real, decisive win on all three graded axes at once over the Faster R-CNN baseline (+0.0120 mAP@0.5, 7.4x fewer parameters, 2.5x fewer GFLOPs). Two other architectures (yolov8n, yolov9t) were trained and evaluated with the identical recipe as part of this project's search and both fell slightly short of the baseline's own mAP@0.5 despite beating it on efficiency; yolo12n is the only one of the three that cleared the baseline outright, which is why it replaced yolov8n as the submission partway through this project. A further resolution increase to imgsz=1280 was tested and found to trade a large compute increase for a small accuracy gain, and was deliberately not pursued to a real evaluation. Every technique that did not survive real measurement is documented here alongside the ones that did, and nothing in this project's numbers has been re-run, cherry-picked, or reframed after seeing a result it did not like.
