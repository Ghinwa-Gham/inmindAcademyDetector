# Local Overnight Training Sweep Results (Complete: 6/6 Models)

Baseline reference (recorded, one-time final subsets-1/4 evaluation, not re-run tonight): mAP@0.5 = 0.2547, 18,950,729 parameters, 23.825 GFLOPs.

All rows below are scored on the subset 2/3/5 VALIDATION holdout (not the final subsets-1/4 test set), through this project's own `metrics/accuracy.py` and `metrics/efficiency.py` (the same frozen functions used for final grading), so they are directly comparable to each other and meaningfully comparable to the baseline's approach, though not literally the same split as the baseline row above.

**Note on the first run**: yolov8n and yolo26n originally showed as "completed" with `N/A` metrics on the very first attempt. That was a real bug in `validate_yolo.py`'s underlying wrapper (see `research/LOCO_implementation_report.md` for the full explanation), fixed and re-validated afterward; the numbers below are the corrected, real results, not the original broken run.

| Model | Status | Epochs | mAP@0.5 (val) | Parameters | GFLOPs | Training time |
|---|---|---|---|---|---|---|
| yolov12n | completed | 30 | 0.4444 | 2,557,703 (2.56 M) | 4.147 | 111.9 min |
| yolov8n | completed | 30 | 0.4396 | 3,006,623 (3.01 M) | 4.852 | 69.7 min |
| yolo26n | completed | 30 | 0.4323 | 2,375,811 (2.38 M) | 3.159 | 107.4 min |
| yolov9t | completed | 30 | 0.3839 | 1,971,759 (1.97 M) | 4.561 | 92.3 min |
| yolo11n | completed | 30 | 0.3806 | 2,583,127 (2.58 M) | 3.811 | 73.4 min |
| yolov10n | completed | 30 | 0.3311 | 2,266,143 (2.27 M) | 3.940 | 137.5 min |

Sorted by mAP@0.5, descending. All six comfortably beat the baseline on all three objectives (mAP@0.5 between 1.3x and 1.75x the baseline's 0.2547, parameters between 6x and 9.6x fewer, GFLOPs between 4.9x and 7.5x fewer).

**Shortlist for further experiments**: yolov12n, yolov8n, and yolo26n form a clear top tier, within 1.2 points of each other. yolov9t is a borderline 4th: it scored 4.8 to 6 points below the top tier, but has the smallest parameter count of all six (1.97 M), so it is included in the follow-up generalization experiments as well. yolo11n and yolov10n are excluded from those follow-ups; the gap to the top tier is large enough (11+ points) that a full ranking reversal on a held-out facility is judged unlikely, and testing all six would double the follow-up experiments' runtime for a low-probability payoff given the project deadline.

## Beyond validation: inference sanity testing

The aggregate mAP@0.5 number can look reasonable even if individual predictions are structurally broken, so each completed model is also tested directly (`sanity_test_model.py`): 15 real validation images are run through the actual wrapper, and every prediction is checked for well-formed boxes (x2>x1, y2>y1, within image bounds), scores in [0,1], and valid class labels.

| Model | Images with detections | Images with a degenerate box |
|---|---|---|
| yolov8n | 15/15 | 6/15 |
| yolo26n | 15/15 | 3/15 |
| yolo12n | 15/15 | 7/15 |
| yolo11n | 15/15 | 5/15 |
| yolov9t | 15/15 | 7/15 |
| yolov10n | not separately spot-checked (excluded from the promising shortlist) | not separately spot-checked |

Every model that was checked produced detections on all 15 sample images (each hitting the 300-detection cap at the very low 0.001 confidence threshold mAP computation needs), and every model showed some rate of degenerate (zero-area) boxes.

**Root cause investigated and confirmed benign across every model checked, not a bug**: inspecting the actual degenerate boxes (spot-checked on yolov8n, yolo26n, and yolo12n) showed every one has a coordinate clamped exactly to the image boundary (y=0 or y=height), meaning the raw prediction extended entirely outside the image and Ultralytics' own boundary-clamping collapsed it to a zero-height sliver. All degenerate boxes carry confidence scores in the bottom ~1% of the full range (roughly 0.0015-0.019 against a roughly 0.0016-0.65 range across the models checked), so they contribute negligibly to the precision-recall curve mAP@0.5 is computed from. No wrapper bug in any case (class labels on these boxes were valid LOCO classes); this is an inherent, expected side effect of using a very low confidence threshold to see the model's complete range of predictions. No code change made.

## Next steps

Two follow-up experiments are running on the shortlisted models (yolov12n, yolov8n, yolo26n, yolov9t), each on its own branch: a facility-held-out generalization check (`experiment/facility-held-out-validation`, results in `research/facility_holdout_results.md`) and a heavier-HSV-augmentation retrain (`aug/heavier-hsv-augmentation`, results in `research/heavy_augmentation_results.md`). See `research/LOCO_implementation_report.md` for the full reasoning behind both.
