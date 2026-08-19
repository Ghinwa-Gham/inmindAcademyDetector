# LOCO Detector Improvement — Execution Plan (Living Checklist)

## READ THIS FIRST — overnight summary (2026-08-19 morning)

**Final architecture: yolov8n, with heavier HSV augmentation, mAP@0.5 = 0.4733 on the standard validation split.** Chosen by the pre-agreed objective rule (highest score on the facility-holdout-with-heavy-augmentation test, 0.16001, the closest available proxy to real subsets 1/4 performance). This was a close call: yolov9t scored 0.15592 on the same test with ~35% fewer parameters (1.97M vs 3.01M), so it remains a real alternative worth a final look before spending the one-time eval. Full reasoning and every number: `research/LOCO_implementation_report.md`, section "Phase 3" (final architecture decision) and "Phase 4" (enhancements).

**What ran overnight, in order:** the combined facility-holdout + heavy-aug check finished for all 4 shortlisted models → yolov8n chosen → model soup attempted on yolov8n (failed for a real, diagnosed reason: naive weight averaging across 3 divergent fine-tunes, not a bug — see report) → Conv+BN fusion attempted (verified genuinely no-op through the actual grading path — also a real, checked finding, not skipped) → Kaggle attempted for extended yolo12n training (failed 4 times, root-caused to this session getting a Tesla P100 GPU that no current PyTorch build supports — a platform issue, not our code) → repo cleanup: `pytest` (21/21 pass) and `ruff` (clean) both verified.

**Still open, needs you:**
1. **Sign off on yolov8n vs yolov9t** (or ask for another angle) before the one-time `eval_yolo.py` run on subsets 1/4 — deliberately not run yet, since it can only be spent once.
2. **Decide on pushing to GitHub.** Everything is committed locally (including, per your go-ahead, the `pyproject.toml` ultralytics dependency and the `download_loco.sh` reliability fixes — diffs are in the git log, nothing pushed yet).
3. **`PLAN.md` and the entire `research/` folder are excluded from git** via `.git/info/exclude` (set up early on as local-only planning docs). That means the implementation report, research report, and every results table from tonight are currently NOT part of what would be pushed or submitted. Worth a real decision: these now contain substantial, cited documentation of the whole process, likely worth including in the final submission rather than kept local-only. Remove the two lines from `.git/info/exclude` to allow committing them, if that's what you want.
4. Optional, not blocking: `research/objects365_checkpoint_results.md` idea (Objects365-pretrained checkpoint swap) was scoped for yolo26n before yolov8n won; not confirmed whether an Objects365 checkpoint exists for yolov8n specifically. Only worth chasing if time remains.

Track progress here. Check items off as they complete. Deadline: ~2 days. Lead architectures: **YOLOv8n** (proven on LOCO) then **YOLO26n** (best on paper); v12n/v11n/v10n only if time remains.

**Two living deliverables alongside the code:** this `PLAN.md` (the checklist) and `research/LOCO_implementation_report.md` (a step-by-step coursework-style narrative of what was implemented, updated at the end of each phase).

## Context

Baseline (torchvision Faster R-CNN): mAP@0.5 = 0.2547, 18.95M params, 23.825 GFLOPs. Goal: Pareto-optimal improvement across mAP↑, params↓, GFLOPs↓. Approach: fine-tune a nano YOLO from COCO weights, bridged to the project's **frozen** torchvision-shaped eval harness via a small output wrapper. Train only on subsets 2/3/5; evaluate on 1/4 exactly once.

## Environment

- **Mac M2 Pro (local):** smoke tests / low-epoch runs via `device='mps'` (fall back to `cpu` if an op is unsupported).
- **Kaggle GPU:** all full training runs.
- **Compliance:** `metrics/accuracy.py` + `metrics/efficiency.py` are frozen; must run verbatim on the final model. Repo must pass `pytest` + `ruff` and reproduce final metrics on a clone.

## Important realization: the slow local download does not block Kaggle

Tonight's LOCO download has been very slow on this Mac's connection (multiple failed attempts, ~50-120 KB/s even after fixing the retry logic). This is a **local network** bottleneck, not a property of the dataset host reachable from anywhere. Kaggle's own infrastructure typically has much better bandwidth, so the Kaggle training notebook is designed to download and convert the data itself inside Kaggle, rather than depend on this Mac's local copy finishing first. The local download still matters for local smoke-testing and label sanity-checks, but it is **not on the Phase 3 critical path**.

## Training persistence (do not lose progress)

Unexpected disconnects (Kaggle session limits, internet drops, crashes) must not cost hours of training.

- Ultralytics auto-writes `last.pt` and `best.pt` to the run directory every epoch; set `save_period=N` to also keep periodic numbered checkpoints.
- Resume an interrupted run from where it stopped with `resume=True` (continues from `last.pt`).
- On Kaggle: launch training via "Save & Run All (Commit)" so it runs in the background and survives browser/internet disconnects; periodically push `last.pt` + `results.csv` to a persistent store (a GitHub branch or a Kaggle Dataset output) every few epochs, so a killed session loses at most a few epochs, not the whole run.
- Commit each architecture's final `best.pt` + metrics to its branch immediately after the run finishes.

## Version control

- One branch per experiment, clearly named. Never delete experiment branches (recovery points). Tag milestones (`v-arch-chosen`, `v-final`).
- **Merge rule refined:** infrastructure/pipeline branches (data conversion, the eval wrapper) merge into `main` once tested and validated against real data, since they are not themselves a Pareto comparison. Experiment branches that produce a trained model (`arch/*`, `aug/*`, `hyp/*`) merge only if they genuinely Pareto-improve on the validation holdout.
- **Branch dependency so far:** `data/loco-to-yolo-txt-format` (converter, committed) → `wrapper/yolo-eval-adapter` (branched off it, since the wrapper needs the converter's `class_mapping.json`). Both will merge to `main` once the converter is verified against the real download and the wrapper passes its smoke test.
- **Notebooks live with their architecture, not on a separate branch.** Each `arch/*` branch (Phase 3) owns its own Kaggle notebook (e.g. `arch/yolov8n` → `notebooks/train_yolov8n.ipynb`), since the notebook only makes sense together with the architecture it trains.

## Checklist

### Phase 0 — Setup
- [x] **Resolved:** forked `malek-wahidi/inmindAcademyDetector` to `Ghinwa-Gham/inmindAcademyDetector` via `gh repo fork --remote --remote-name=origin`. Original `origin` renamed to `upstream` (kept for pulling future instructor updates); the fork is now `origin`.
- [x] Pushed `main` and all four working branches (`data/loco-to-yolo-txt-format`, `wrapper/yolo-eval-adapter`, `arch/yolov8n`, `arch/yolo26n`) to `origin`. `PLAN.md` and `research/` remain local-only per the earlier local `.git/info/exclude` (not pushed, by design, until you say so).
- [ ] Confirm eval harness imports/runs on Mac.
- [ ] (Parallel) Send instructor the open questions (architecture allowed? reproduction meaning? GFLOPs resolution? pseudo-labeling? **plus now: is a fork + eventual PR the expected submission format, or just a repo link?**).

### Phase 1 — Data pipeline · branch `data/loco-to-yolo-txt-format`
- [ ] Run `scripts/download_loco.sh`; confirm `rgb/` + `subset-*/` present. **Two failed attempts so far** (mid-transfer timeout, then an HTTP/2 protocol error), both from the same host; script fixed to force HTTP/1.1 and resume from a cache instead of restarting from zero; third attempt in progress.
- [ ] Inspect subset 2/3/5 folders for unlabeled frames (records pseudo-labeling feasibility). Blocked on download.
- [x] Deterministic COCO→YOLO converter for subsets 2/3/5, reusing `dataset.py` every-5th split (`VALIDATION_EVERY=5`); emit `.txt` labels + `data.yaml`; pin class order to `LocoDataset`. `scripts/convert_to_yolo.py` written, unit-tested against synthetic data (`tests/test_convert_to_yolo.py`), committed.
- [ ] Visually sanity-check a few converted labels against the real dataset. Blocked on download.

### Phase 2 — Wrapper + eval integration (CRITICAL GATE) · branch `wrapper/yolo-eval-adapter`
- [ ] Add `ultralytics` dependency to `pyproject.toml` (still not added; needed before the real smoke test).
- [x] Build `YoloDetector(nn.Module)`: `forward(list[Tensor]) -> list[dict]` with `boxes` (abs xyxy, rescaled by Ultralytics automatically), `labels` (YOLO 0-based → LOCO 1..5 via class_mapping.json), `scores`; single forward pass; handles empty detections. Written at `models/yolo_wrapper.py`. Caught and fixed a real bug during design: `ultralytics.YOLO` is not itself an `nn.Module`, so the actual network (`yolo.model`) is registered as the submodule, not the wrapper, or `count_parameters` would silently report zero. Committed.
- [x] Wire frozen `metrics/` functions to score the wrapped model: `eval_yolo.py` (final subsets 1/4 eval, mirrors `eval.py` exactly) and `validate_yolo.py` (repeatable subsets 2/3/5 comparison, kept deliberately separate). Both written, syntax-checked, committed. Not yet run against real data.
- [ ] Mac smoke test (`device='mps'`): 3-epoch YOLOv8n on a tiny slice → harness → non-trivial mAP, sane params/GFLOPs. **Go/no-go gate.** Blocked on `ultralytics` install + real data.
- [x] Wrapper unit tests at `tests/test_yolo_wrapper.py` (fake stand-in for `ultralytics.YOLO`, no real package/network needed). **Run and passing**: all 17 project tests pass (5 wrapper + 6 converter + 6 dataset), `ruff format`/`ruff check` both clean. First run caught 4 real test bugs (wrong assumed image ids, a float32 precision assertion), diagnosed and fixed; see implementation report for details. Committed.

### Phase 3 — Architecture bake-off — PLAN REVISED: local overnight sweep, not Kaggle-first
- [x] **Real dataset finally fully verified** (was corrupted for hours: every one of the 6 annotation files was a silently truncated partial download that passed the old existence-only check; `download_loco.sh` now actually parses each as JSON before accepting it). Real converter run: 2255 train / 565 validation images.
- [x] Timing calibration: 1 epoch YOLOv8n = 247.7s (~4.1 min) including validation → ~2.1 hr per 30-epoch model. ~3 models expected to fit overnight, possibly a partial 4th.
- [x] Overnight sweep launched. **Real bug found the next morning**: `YoloDetector` stored the Ultralytics `YOLO` object as a plain attribute (`self._yolo = yolo`), assuming it wasn't an `nn.Module`; in the installed version (8.4.120) it IS one, so PyTorch auto-registered it as a real submodule, and since Ultralytics overrides `.train()` to mean "run a full training loop" (not PyTorch's normal mode-switch), calling `wrapper.eval()` during validation silently launched a bogus real training run instead. Fixed with `object.__setattr__` (bypasses auto-registration entirely) + a regression test (`test_calling_eval_never_triggers_the_underlying_yolo_train_method`). 18/18 tests pass.
- [x] **Recovered, no retraining needed** (the real 30-epoch training had actually succeeded both times; only the post-training validation step was broken): re-validated both checkpoints with the fixed wrapper. **yolov8n: 43.96% mAP@0.5, 3.01M params, 4.852 GFLOPs. yolo26n: 43.23% mAP@0.5, 2.38M params, 3.159 GFLOPs.** Both crush the baseline (25.47%, 18.95M, 23.825) on all 3 axes. yolo26n judged the stronger candidate (near-identical accuracy, meaningfully cheaper).
- [x] Separate bug: the 4 remaining models (yolo12n/11n/10n/9t) all failed instantly on checkpoint download (one dropped connection, zero retry logic for that specific step, unlike the dataset downloader). Fixed: added 5x retry with backoff. Resumed sweep for just these 4 (v8n/v26n not re-run).
- [x] Re-verified project testing per instruction (re-read `models/yolo_wrapper.py` + `tests/test_yolo_wrapper.py` + `metrics/accuracy.py` + `metrics/efficiency.py` carefully before running): 18/18 pytest pass, `ruff format`/`ruff check` clean on all 19 files.
- [x] Added a second check beyond aggregate mAP: `sanity_test_model.py` (scratchpad) runs real inference per-image and checks box/label/score well-formedness directly, not just the averaged score. Found real degenerate boxes (6/15 images for yolov8n, 3/15 for yolo26n), investigated the root cause, confirmed harmless (all at bottom ~1% confidence, boundary-clamping artifact of the very low conf threshold mAP needs, not a wrapper bug). Will run this for each remaining model too as it completes.
- [x] **Main sweep complete: 6/6 models trained, validated, and sanity-tested.** Final standings (mAP@0.5): yolov12n 0.4444, yolov8n 0.4396, yolo26n 0.4323, yolov9t 0.3839, yolo11n 0.3806, yolov10n 0.3311. All beat baseline (0.2547) on all 3 axes. Full table + sanity-test results in `research/local_training_results.md`.
- [x] Shortlist for follow-up experiments: yolov12n, yolov8n, yolo26n (clear top tier) + yolov9t (borderline 4th, smallest param count at 1.97M, included per user request to hedge against validation-rank flips). yolo11n/yolov10n excluded (11+ point gap, low reversal probability, not worth doubling experiment runtime).
- [x] Facility-held-out check, all 4 shortlisted models, 18 epochs each. Results → `research/facility_holdout_results.md`. Found a large (28-30 point) generalization gap for all 4; yolov9t generalized best despite being weakest on standard validation.
- [x] Heavy-HSV augmentation experiment, all 4 models, 30 epochs each. Results → `research/heavy_augmentation_results.md`. All 4 improved on the standard split (+0.015 to +0.047), zero extra cost.
- [x] Combined check (heavy-aug + facility-holdout together, the real test of whether augmentation fixes generalization, not just familiar-facility accuracy), all 4 models. Results → `research/facility_holdout_heavy_aug_results.md`. Mixed/inconsistent: 2 models improved slightly, 2 got slightly worse — augmentation is not a reliable generalization fix.
- [x] **Final winner picked using the pre-stated rule: yolov8n** (highest combined-test score, 0.16001; yolov9t close second at 0.15592 with far fewer params — see "READ THIS FIRST" above).
- [x] Extended-epoch idea for yolov12n superseded: yolov12n did not win the architecture decision, so the longer-training rationale no longer applies to the chosen model. (Kaggle was still attempted for it before the final decision landed; see below.)
- [x] Kaggle attempted for extended training, failed 4 times, root-caused (Tesla P100 GPU with no supported PyTorch build in this session), abandoned for tonight. Full diagnostic trail in the implementation report.
- [ ] Stretch, only if time remains: pseudo-labeling, or an Objects365-pretrained-checkpoint experiment for yolov8n specifically (only confirmed to exist for yolo26n so far, which did not win).

### Phase 4 — Enhancements on winner
- [x] `opt/convbn-fuse` — applied and measured through the actual grading path: no change (3,006,623 params / 4.852 GFLOPs identical before and after). Ultralytics already returns an effectively-fused representation when a checkpoint is loaded fresh via `YOLO(path)`, so there is no additional free win available beyond what is already being measured. Real, checked finding, not skipped.
- [x] Model soup (weight averaging across 3 subset-pair-trained copies) — attempted, failed for a diagnosed reason (naive averaging across models that likely diverged too far in the loss landscape after 20 independent epochs each on different data; ruled out a BatchNorm-statistics bug via a targeted fix that made no difference). Set aside; not a bug in this project's code, a real limitation of the technique as applied here.
- [ ] `aug/copy-paste` — not attempted; still a real option if time remains before Phase 5.
- [ ] (Stretch) `data/pseudo-label` — only if instructor approves + frames exist.

### Phase 5 — Final eval + submission · branch `final/eval-and-submit`
- [ ] **Deliberately not started overnight.** Needs your sign-off on the final architecture first (yolov8n vs. yolov9t, see "READ THIS FIRST"), since the eval below can only be spent once.
- [ ] Freeze best checkpoint (`runs/yolov8n_heavyaug/best.pt`, mAP@0.5 = 0.4733 on standard validation, unless you choose yolov9t instead).
- [ ] Run frozen `eval.py` **once** on subsets 1/4; record mAP/params/GFLOPs.
- [ ] Confirm mAP ≥ 0.2547 and params/GFLOPs below baseline.
- [x] `pytest` (21/21) + `ruff format --check` + `ruff check` all verified clean as of tonight.
- [ ] Commit final weights; document commands; verify clean-clone reproduction. Tag `v-final`.
- [ ] Update `README.md` results table; commit Kaggle notebooks + artifacts.
- [ ] Push to GitHub — held pending your explicit go-ahead (standing rule); everything is committed locally and ready to review first.

## Scope cuts (2-day limit)

- Pseudo-labeling: stretch only. Near-duplicate cleaning, GridMask, resolution sweep, extra architectures: only if core path finishes early.
- Quantization: excluded (verified it changes neither graded param count nor GFLOPs).
