# Heavier HSV Augmentation Experiment

Same standard train/validation split as the main sweep (subsets 2/3/5, every-5th-image validation), same 30 epochs, same wrapper-based scoring via validate_yolo.py. Only difference: HSV augmentation strength raised to {'hsv_h': 0.03, 'hsv_s': 0.95, 'hsv_v': 0.7} (Ultralytics defaults are hsv_h=0.015, hsv_s=0.7, hsv_v=0.4).

| Model | Standard-augmentation mAP@0.5 | Heavy-HSV mAP@0.5 | Change | Training time |
|---|---|---|---|---|
| yolov8n | 0.4396 | 0.4733 | +0.0337 | 69.6 min |
| yolo26n | 0.4323 | 0.4469 | +0.0146 | 112.3 min |
| yolo12n | 0.4444 | 0.4759 | +0.0315 | 104.6 min |
| yolov9t | 0.3839 | 0.4312 | +0.0473 | 88.6 min |
