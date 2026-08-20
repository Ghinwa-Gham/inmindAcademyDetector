# Second-Round Enhancement Experiments: Input Resolution and Class Weighting

Both trained on Kaggle (Tesla T4x2), on top of the winning recipe (yolov8n, heavier HSV augmentation, standard subsets 2/3/5 split), 30 epochs. Scored through this project's own frozen `validate_yolo.py` / `metrics/` functions, at the stated evaluation resolution.

## Class weighting (cls_pw): no improvement

Added `cls_pw=1.0` (full inverse-frequency class weighting) to counter LOCO's severe class imbalance (forklift roughly 598 instances versus pallet roughly 120,000). Scored 0.4720 mAP@0.5, marginally below the current best of 0.4733. Class weighting evidently traded common-class accuracy for rare-class recall without a net mAP gain. Not adopted.

## Higher input resolution (imgsz=960): a real, verified improvement

| Model / evaluation | mAP@0.5 | Parameters | GFLOPs |
|---|---|---|---|
| Previous best (yolov8n heavy-HSV, trained and evaluated at 640) | 0.4733 | 3,006,623 | 4.852 |
| imgsz=960-trained model, evaluated at 640 | 0.4651 | 3,006,623 | 4.852 |
| imgsz=960-trained model, evaluated at 960 | **0.5225** | 3,006,623 | 10.311 |
| Baseline (must beat on all three axes) | 0.2547 | 18,950,729 | 23.825 |

**Finding**: training and evaluating at 960 pixels instead of 640 raises mAP@0.5 from 0.4733 to 0.5225, an improvement of roughly 0.049 (about 5 points). This is consistent with LOCO being a small-object-heavy dataset, where higher resolution recovers detail that 640 pixels loses. Parameters are unchanged (3.01M, far below the baseline's 18.95M). GFLOPs rise to 10.311 but remain well below the baseline's 23.825, so the model still beats the baseline decisively on all three graded axes; it is simply a different, higher-accuracy Pareto point that spends some of the large GFLOPs headroom the 640 model was leaving unused.

**An important evaluation-consistency point, verified rather than assumed**: the same 960-trained checkpoint scores *worse* (0.4651) when evaluated at 640 than the original 640 model does, because of the train/test resolution mismatch. The benefit only appears when the model is evaluated at the same 960 resolution it was trained for. The GFLOPs figure is honest at each resolution (4.852 at 640, 10.311 at 960), measured by the frozen `metrics/efficiency.py` tracing the actual forward pass. Adopting this result therefore requires the final evaluation (`eval_yolo.py` and the wrapper it uses) to run at 960, and the reported GFLOPs must be the 960 figure (10.311), not the 640 one. Both numbers are recorded here so the trade-off is explicit. The internal-versus-frozen-metric gap seen with other experiments held here too (Ultralytics reported 0.6853 internally for this run), which is exactly why the frozen `validate_yolo.py` figure at the matched resolution, 0.5225, is treated as the real result.

**Numbers cross-check**: the GFLOPs ratio 10.311 / 4.852 = 2.13 is close to the expected (960/640)^2 = 2.25 for a resolution change, confirming the measurement is behaving as it should rather than reflecting an error.
