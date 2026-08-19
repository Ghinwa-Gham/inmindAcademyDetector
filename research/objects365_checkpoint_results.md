# Objects365-Pretrained Checkpoint Experiment (yolo26n)

Tests whether fine-tuning yolo26n from Ultralytics' Objects365-pretrained checkpoint (`yolo26n-objv1-150.pt`, ~600K images / 365 classes) transfers better to LOCO than the usual COCO-pretrained one. Run on Kaggle (T4x2) after the local attempt failed on a wrong checkpoint filename guess (the real name was found by checking Ultralytics' docs directly).

| Split | COCO-pretrained yolo26n | Objects365-pretrained yolo26n | Change |
|---|---|---|---|
| Standard split (subsets 2/3/5, this project's frozen `validate_yolo.py`) | 0.4323 | 0.3904 | -0.0419 |
| Facility-holdout, held-out subset 5 (Ultralytics internal, screening signal) | 0.1385 | 0.1432 | +0.0047 |

**Verdict: not an improvement.** Objects365 pretraining scores worse than COCO pretraining on this project's actual graded metric, and only a negligible, likely noise-level improvement on the facility-generalization screening check. Not adopted.

**A discrepancy worth recording honestly, not glossed over**: Ultralytics' own internal validation metric during the standard-split training run reported 0.5672, a much higher number than the 0.3904 this project's frozen `validate_yolo.py` measured on the identical checkpoint and identical data split (verified: both used the exact same 2255 training / 565 validation image conversion). This gap is far larger than has been seen between the two measurement methods for any other model this project trained, and the cause was not identified before time ran out to investigate further. The frozen `validate_yolo.py` number, not Ultralytics' self-reported figure, is what this project's conclusions are based on, consistent with this project's practice throughout of trusting the actual grading path over a tool's own self-reported number.
