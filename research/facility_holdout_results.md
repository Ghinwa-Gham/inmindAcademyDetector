# Facility-Held-Out Generalization Check

Trained on subsets 2+3 only, validated on the entire held-out subset 5 (a facility never seen in training). Numbers are Ultralytics' own internal mAP@0.5 (not this project's frozen metrics/accuracy.py), used here only as a relative screening signal, not the graded final number.

**Note on the yolo12n row**: the orchestrator script's model name (`yolo12n`, matching the Ultralytics checkpoint filename `yolo12n.pt`) does not match the label used for that architecture in `local_training_results.md` (`yolov12n`), so the script's automatic lookup of the standard-split score fell through to an unrelated table further down that file (the sanity-testing table, which happens to also have a `yolo12n` row) and recorded a blank value. Corrected by hand to the real value (0.4444) from `local_training_results.md`; the held-out-facility score and gap were unaffected, since only the lookup of the already-known standard-split number was wrong.

| Model | Standard-split mAP@0.5 | Facility-holdout mAP@0.5 (subset 5 unseen) | Gap | Training time |
|---|---|---|---|---|
| yolov8n | 0.4396 | 0.15727 | +0.2823 | 41.9 min |
| yolo26n | 0.4323 | 0.13849 | +0.2938 | 60.1 min |
| yolo12n | 0.4444 | 0.14884 | +0.2956 | 47.7 min |
| yolov9t | 0.3839 | 0.16444 | +0.2195 | 46.7 min |
