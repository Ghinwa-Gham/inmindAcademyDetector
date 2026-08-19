# Facility-Held-Out Check With Heavier HSV Augmentation

Combines the two earlier follow-up experiments: trained on subsets 2+3 only (subset 5 entirely unseen), with the same heavier HSV augmentation as the standalone augmentation experiment ({'hsv_h': 0.03, 'hsv_s': 0.95, 'hsv_v': 0.7}). 18 epochs, same screening budget as the original facility-holdout check. 'Gap closed' is how much of the original standard-augmentation generalization gap this recovers: (heavy-aug holdout score) minus (standard-aug holdout score); positive means heavier augmentation helped generalization, not just same-facility accuracy.

| Model | Standard mAP@0.5 (heavy aug) | Holdout mAP@0.5 (standard aug) | Holdout mAP@0.5 (heavy aug) | Gap closed | Training time |
|---|---|---|---|---|---|
| yolov8n | 0.4733 | 0.15727 | 0.16001 | +0.0027 | 38.2 min |
| yolo26n | 0.4469 | 0.13849 | 0.13426 | -0.0042 | 59.4 min |
| yolo12n | 0.4759 | 0.14884 | 0.15103 | +0.0022 | 49.2 min |
| yolov9t | 0.4312 | 0.16444 | 0.15592 | -0.0085 | 47.9 min |
