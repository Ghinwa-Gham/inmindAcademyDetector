# LOCO Dataset Research: Objectives, Baseline, and Candidate Architectures

|             |                                                                          |
| ----------- | ------------------------------------------------------------------------ |
| **Project** | InMind Academy Detector, LOCO Object Detection                           |
| **Title**   | LOCO Dataset Research: Objectives, Baseline, and Candidate Architectures |
| **Student** | Ghinwa Ghamrawi                                                          |
| **Date**    | Aug 16, 2026                                                             |

## Introduction

This report exists to introduce readers unfamiliar with object-detection terminology to the key metrics and concepts needed to understand this project's research findings. The report first explains the project's three optimization objectives (accuracy, model size, and computational cost) and the baseline measurement. It then presents research findings on the LOCO dataset and candidate model architectures that could improve upon the baseline across all three objectives simultaneously.

## Understanding the Three Objectives

Object detection is the task of having a machine-learning model draw a box around each object it finds in an image and label what class that object is. For example, the model might draw boxes around pallets in a warehouse photograph and label each box as "pallet" or identify a forklift and label it as "forklift." This project pursues three competing objectives: accuracy, model size, and computational efficiency.

### Objective 1: mAP@0.5 (Accuracy)

The accuracy of an object-detection model is measured using a metric called mAP@0.5 (mean Average Precision at Intersection over Union 0.5).

**What Intersection over Union means**: when a model predicts a box around an object, the prediction must be compared to the true box from the manual annotations. Intersection over Union (IoU) is the ratio of the overlapping area between the predicted box and the true box, divided by the combined (union) area of both boxes. The IoU is a number between 0 (no overlap at all) and 1 (the boxes match perfectly).

As shown in Figure 1, IoU compares predicted and true boxes to check whether the prediction is spatially correct: an IoU of 0 means the two boxes do not overlap at all, an IoU of 0.5 means the overlapping area is half of the combined area, and an IoU of 1.0 means the two boxes match exactly.

![Figure 1: Intersection over Union (IoU) concept diagram](figures/fig1_iou.svg)

_Figure 1: Intersection over Union (IoU) compares a predicted box against the true box; mAP@0.5 only counts a prediction as correct when this ratio is at least 0.5._

**What "@0.5" means**: the "@0.5" in mAP@0.5 specifies the IoU threshold. A prediction is only counted as correct if its IoU with the true box is at least 0.5, meaning the overlap must be at least half the combined area. Predictions with lower IoU are treated as false positives (incorrect detections).

**What Average Precision means**: Average Precision (AP) is computed per object class by examining all the model's predictions, sorting them from most confident to least confident, and measuring the trade-off between precision (how many predictions are correct |purity) and recall (how many true objects were found |coverage). This yields one number between 0 and 1 for each class, where higher is always better.

**What "mean" means**: the "m" in mAP stands for mean. The AP is computed separately for each of LOCO's five object classes (forklift, pallet truck, pallet, small load carrier, and stillage), and then those five AP values are averaged together into a single mAP number. This single number summarizes the model's accuracy across all classes.

**How mAP@0.5 is reported**: mAP@0.5 is typically shown as either a percentage (0% to 100%) or a decimal (0 to 1). Higher values always indicate better accuracy. No additional unit is needed beyond this 0 to 1 or 0 to 100 percent scale; the number itself fully describes accuracy relative to the metric's definition.

### Objective 2: Parameters (Model Size)

A neural network is composed of millions of adjustable numeric weights that the model learns during training. "Parameters" simply counts how many of these weights the model contains, typically reported in millions (M). For example, one of the candidate architectures discussed later in this report, YOLO11n, has about 2.6 million parameters, compared with the baseline's 18.95 million.

Fewer parameters matter for practical deployment because a smaller parameter count makes the model file smaller to store and load onto a device. A smaller model generally requires less memory (RAM) to run, and can be deployed to more types of hardware, including edge devices like mobile phones or embedded systems in warehouses.

### Objective 3: GFLOPs per Image (Compute Cost)

The term "FLOPs" stands for floating-point operations, the basic arithmetic (additions, multiplications) that the model performs to process one image. "GFLOPs" means billions of floating-point operations; a model with 8.7 GFLOPs performs 8.7 billion arithmetic operations per image.

Fewer GFLOPs matter because a model that requires fewer operations runs faster and consumes less energy per image. For real-time applications or resource-constrained environments (such as edge devices in logistics facilities), minimizing GFLOPs is critical for achieving practical inference speed.

### Why These Three Objectives Pull Against Each Other: Pareto-Optimality

A larger, more computationally expensive model typically achieves higher accuracy than a smaller, cheaper model. This means there is a natural trade-off between the three objectives. It is rare for one model to be strictly better than another on all three dimensions simultaneously.

In Pareto-optimal analysis, a candidate model is said to be "dominated" if some other candidate is at least as good on all three dimensions (equal or better accuracy, equal or fewer parameters, equal or fewer GFLOPs) and strictly better on at least one dimension. A model that is not dominated by any other candidate is called "Pareto-optimal," meaning no other submission can point to an alternative that is simply better across the board on all metrics.

Figure 2 illustrates this concept with a made-up example. In the diagram, green points represent models that are not beaten on every axis by any other candidate (they are Pareto-optimal). Gray points are dominated by at least one green point and should be rejected. The red diamond represents the baseline reference model against which all submissions are compared.

![Figure 2: Illustrative Pareto-optimality diagram](figures/fig2_pareto.svg)

_Figure 2: An illustrative example of Pareto-optimality. Green points are not beaten on every axis by any other candidate; the gray points are dominated by a green point; the baseline (red diamond) is the reference every submission is compared against. The numbers in this figure are made up for illustration only._

## The Baseline

A baseline is the reference result being compared against in any research project. It is typically established using a well-known, standard model and dataset split. For this project, the baseline uses the model `fasterrcnn_mobilenet_v3_large_fpn` from the PyTorch torchvision library, trained with LOCO's five object classes plus a background class.

The baseline result was produced as follows. The model was trained only on LOCO subsets 2, 3, and 5, with a held-out validation slice carved from those subsets (one in five images) reserved for monitoring and selecting the best checkpoint. Subsets 1 and 4 were not touched during training and were reserved as a pristine hold-out for this one-time final evaluation. On subsets 1 and 4, the following metrics were measured:

| mAP@0.5         | Parameters                       | GFLOPs |
| --------------- | -------------------------------- | ------ |
| 0.2547 (25.47%) | 18,950,729 (about 18.95 million) | 23.825 |

_Table 1: Baseline results for `fasterrcnn_mobilenet_v3_large_fpn`, measured once on LOCO subsets 1 and 4._

Table 1 shows the baseline performance. An mAP@0.5 of 0.2547 means the baseline achieves 25.47% accuracy on LOCO's object classes under the mAP@0.5 metric. The model contains approximately 18.95 million learnable parameters, making it a full-size detector. It requires 23.825 GFLOPs to process a single image.

It must be noted explicitly that according to this project's rules, any future submission must achieve an mAP@0.5 of at least 0.2547 (equal to or better than the baseline) to qualify for a Pareto comparison. Improvements in fewer parameters or fewer GFLOPs alone do not satisfy the project requirements if accuracy falls below this floor.

## Research

### What the LOCO Dataset Contains

The LOCO dataset comprises 37,988 total images captured across 5 real logistics facilities using low-cost cameras [1][2]. Of these, 5,593 images are manually annotated, producing 152,421 total annotations, spanning 5 object classes: forklift, pallet truck, pallet, small load carrier (SLC), and stillage [1][2]. These five classes cover the main objects of interest in the warehouse and logistics operations where the dataset was collected.

The dataset exhibits severe class imbalance, a known challenge in object detection. The pallet class has approximately 120,445 annotations, the most abundant, while the forklift class has only about 598 annotations, the sparsest [3]. Pallet truck, SLC, and stillage fall in between. This imbalance reflects the real-world distribution of these objects in logistics facilities but creates a training challenge for models that must learn equally well from both frequent and rare classes.

Annotations are stored in COCO JSON format, a standard interchange format for object-detection datasets [2]. The dataset is released under the CC0-1.0 public domain license, making it freely available for research [2]. An important characteristic of LOCO is that no single official train/test split is enforced by the dataset itself. Consequently, every published paper that uses LOCO defines its own split, meaning mAP numbers across different papers are not directly comparable to each other or to this project's baseline, which uses a specific fixed split (train on subsets 2, 3, 5; evaluate once on subsets 1 and 4) [1][2][3].

### How Reported Accuracy on LOCO Has Progressed Over Time

The original 2020 LOCO paper reported 41.0% mAP@0.5 using YOLOv4 as its best result, substantially above Faster R-CNN's 20.2% and YOLOv4-tiny's 22.1% on the original dataset split (subsets 2, 3, 4 for training; subsets 1, 5 for validation) [1]. This established YOLO-series models as the leading architecture for LOCO at that time.

In 2021, a synthetic self-training approach demonstrated the value of augmenting real data with machine-generated examples [4]. By adding 7,315 machine-generated synthetic images to LOCO's real training data, the paper improved mAP@0.5 by approximately 12 percentage points over the baseline, showing that data augmentation and synthetic data can be powerful levers when annotated examples are scarce [4].

A major step forward came in 2022, when research re-evaluated the LOCO dataset using the same YOLOv4 architecture but with a revised split (moving subset 5 into training, resulting in roughly a 78 percent to 22 percent train/validation split) and tuned hyperparameters [3]. This improvement more than doubled the original 41% result, reaching 64.54% mAP@0.5, and with added data augmentation, 64.79% [3]. The per-class breakdown showed pallet at 68.39%, stillage at 67.31%, small load carrier at 62.33%, forklift at 60.76%, and pallet truck at 58.01%, revealing that even the smallest classes achieved respectable accuracy with this configuration [3].

In 2024, a YOLOv4-Tiny model integrated with ROS (Robot Operating System) for real-time warehouse automation reached 46% mAP@0.5 [5]. This result is notable because it outperformed the original full-size YOLOv4 baseline while using a much smaller, lighter "tiny" variant, suggesting that model efficiency improvements can be achieved without sacrificing baseline accuracy.

Also in 2024, a paper titled DMZoomNet proposed combining deep learning detection with distance information specifically to handle LOCO's densely packed, occluded warehouse scenes, and reported outperforming prior detectors on LOCO [6]. However, its exact numeric results were not accessible due to a publisher paywall, so the specific source of the distance information and the magnitude of the improvement could not be confirmed for this report.

In 2025, the research landscape accelerated. One paper used YOLOv8n (the "nano" variant of YOLOv8, containing approximately 3.2 million parameters) on all 5 LOCO classes at 640x640 resolution and achieved 66.1% mAP@0.5 (39.7% at the stricter mAP@0.5:0.95 metric), representing the highest confirmed LOCO result found in this research [7]. Critically, this result was achieved with a far smaller model than any of the earlier full-size results, demonstrating that nano-tier models can reach state-of-the-art accuracy on LOCO.

The same 2025 paper also experimented with splitting the detection task into two specialized YOLOv8n models: one for "transporting tools" (forklift and pallet truck) at 256x256 resolution and one for "goods-carrying tools" (pallet, SLC, stillage) at 384x384 resolution [7]. This class-specific two-model approach reached a slightly lower 64.85% mAP@0.5 but demonstrated a critical efficiency gain: the combined model ran 30.6% faster on an NVIDIA Jetson Nano edge device, achieving 102.5 milliseconds combined inference time versus 147.7 milliseconds for the single all-classes model [7]. This shows a direct path to meeting both accuracy and computational-efficiency objectives simultaneously.

A related but separate 2025 paper by the same research group tested YOLOv4, YOLOv4-Tiny, YOLOv8, YOLOv8n, YOLOv9, and YOLOv10 on LOCO with a further revised train/test split, and reported achieving state-of-the-art inference times for YOLOv4-Tiny and YOLOv8n on a Jetson Nano [8]. However, its detailed mAP, parameter, and GFLOPs numbers were not accessible due to a publisher paywall.

**Synthesis of accuracy progress**: the best confirmed, reproducible accuracy figures on LOCO sit around 64 percent to 66 percent mAP@0.5, achieved independently by two different research groups using two different train/test splits. The 2025 result achieving 66.1% with a nano-sized model is particularly relevant because it reached that accuracy with a much smaller model rather than a full-size one, which is exactly the direction of the Pareto-optimal trade-off this project is pursuing.

**Important caveat**: none of these published numbers were measured on this project's exact train/evaluation split, and several used annotation-based splits rather than a clean image-based holdout, which tends to inflate reported mAP relative to a stricter split like this project's. These figures should be read as evidence of architectural headroom in the candidate models, not as a number this project should expect to directly reproduce.

### Candidate Lightweight Architectures for the Three-Objective Trade-Off

Table 2 presents general-purpose COCO dataset benchmark specifications for candidate architectures. These figures are used here only as a reference point for each architecture's efficiency characteristics; they are not LOCO-specific results.

| Model                  | COCO mAP@0.5:0.95 | Parameters (M) | GFLOPs    | Source |
| ---------------------- | ----------------- | -------------- | --------- | ------ |
| LeYOLO-Nano            | 26.9              | 0.37           | 0.65      | [9]    |
| PP-PicoDet-S           | 30.6              | 0.99           | 1.08      | [10]   |
| NanoDet-Plus-m (320px) | 27.0              | 1.17           | 0.9       | [11]   |
| LeYOLO-Small           | 32.5              | 1.78           | 3.16      | [9]    |
| PP-PicoDet-M           | 34.3              | 2.15           | 2.5       | [10]   |
| YOLOv9-t               | 38.3              | 2.0            | 7.7       | [12]   |
| YOLOv10n               | 38.5              | 2.3            | 6.7       | [13]   |
| YOLO11n                | 39.5              | 2.6            | 6.5       | [14]   |
| YOLOv8n                | 37.3              | 3.2            | 8.7       | [15]   |
| YOLOv12n               | 40.6              | 2.56           | 6.3       | [16]   |
| **YOLO26n**            | 40.9              | 2.4            | 5.4       | [28]   |
| **YOLOv13n**           | 41.6              | 2.5            | 6.4       | [29]   |
| RTMDet-tiny            | 41.1              | approx. 4.8    | approx. 8 | [17]   |
| YOLOv9-s               | 46.8              | 7.2            | 26.7      | [12]   |
| YOLOv10s               | 46.3              | 7.2            | 21.6      | [13]   |
| YOLO11s                | 47.0              | 9.4            | 21.5      | [14]   |
| YOLOv12s               | 48.0              | 9.3            | 21.4      | [16]   |
| RT-DETRv2-s            | 47.9              | 20             | 60        | [18]   |

_Table 2: COCO mAP@0.5:0.95, parameter count, and GFLOPs for candidate lightweight architectures, smallest variants only._

Every nano-tier model in Table 2 (roughly 2 to 3.5 million parameters, 6 to 9 GFLOPs) already has 4 to 50 times fewer parameters and GFLOPs than this project's baseline (18.95 million parameters, 23.825 GFLOPs). This represents a massive efficiency advantage. YOLOv8n is the one entry in this table with a directly confirmed LOCO result of 66.1% mAP@0.5, making it the most evidence-backed starting point for this project [7]. YOLOv9-t, YOLOv10n, YOLO11n, and YOLOv12n are progressively newer and more COCO-efficient but currently unproven on LOCO specifically. Two 2026-era additions deserve attention. YOLO26n, released in early 2026, reports the strongest nano-tier trade-off found in this survey: it lists the highest accuracy, the fewest parameters, and the lowest GFLOPs of the mainstream nano models all at once (40.9 percent COCO mAP, 2.4 million parameters, 5.4 GFLOPs), and it fine-tunes through the same standard Ultralytics tool as YOLOv8n, so adopting it costs no extra engineering. YOLOv13n reports marginally higher accuracy (41.6 percent) but lives in a separate code repository rather than the standard Ultralytics package, which adds integration and reproducibility friction for a small accuracy difference. One caveat applies to both: their specifications are vendor-reported or author-reported figures rather than numbers independently reproduced in this research, and neither has any published result on LOCO specifically, so they should be treated as strong paper candidates to validate, not as guaranteed outcomes.

A concern for the smallest tier of models (LeYOLO-Nano, PP-PicoDet-S, NanoDet-Plus-m) is their lower COCO accuracy in the high 20s to low 30s. Given how few annotated examples exist for LOCO's smallest classes (forklift has only about 598 annotations and pallet truck about 2,827 [3]), these ultra-lightweight models may struggle to achieve the baseline accuracy floor of 25.47% mAP@0.5 on LOCO specifically. They should be treated as riskier choices without LOCO-specific pre-training or fine-tuning validation.

### Licensing and Fine-Tuning Compatibility

The project rules state that pretrained models are only permitted when fine-tuned, not when used frozen and off-the-shelf. Table 3 lists licensing and availability for the top candidate architectures.

| Model    | License                                                                       | COCO-pretrained weights publicly available | Fine-tuning support                                                                                                         |
| -------- | ----------------------------------------------------------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| YOLOv8n  | AGPL-3.0 (or Ultralytics Enterprise license for closed-source commercial use) | Yes, `yolov8n.pt`                          | Yes, standard Ultralytics training pipeline                                                                                 |
| YOLOv9-t | GPL-3.0                                                                       | Yes, `yolov9t.pt`                          | Yes, standard Ultralytics training pipeline                                                                                 |
| YOLOv10n | AGPL-3.0                                                                      | Yes, `yolov10n.pt`                         | Yes, standard Ultralytics training pipeline                                                                                 |
| YOLO11n  | AGPL-3.0 (or Enterprise license for closed-source commercial use)             | Yes, `yolo11n.pt`                          | Yes, standard Ultralytics training pipeline                                                                                 |
| YOLOv12n | AGPL-3.0                                                                      | Yes, detection-only pretrained weights     | Yes, standard Ultralytics training pipeline (detection task only; other tasks like segmentation have no pretrained weights) |

_Table 3: License terms and pretrained-weight availability for the nano-tier YOLO candidates._

All five of these models publicly provide COCO-pretrained weights that can be fine-tuned through the same standard `ultralytics` Python package training command. Consequently, all five satisfy the project's fine-tuning requirement. YOLOv9 originated from independent academic authors (Wang et al.) and YOLOv10 from Tsinghua University, both later integrated into the same Ultralytics package as YOLOv8, YOLO11, and YOLOv12. Despite their different original sources, all five use the same familiar training workflow, making adoption straightforward.

### A Possible Future Strategy: Pseudo-Labeling the Unlabeled Images

**How this question arose**: This idea emerged organically during the dataset investigation, and its conceptual origins are reconstructed here after the fact. The chain of reasoning proceeded as follows: the report established that LOCO contains 5,593 annotated images producing 152,421 annotations, which works out to approximately 27 annotations per image on average, confirming that each LOCO image is a busy scene containing many objects. This prompted the question: why are only 5,593 of the dataset's 37,988 total images labeled at all? The LOCO authors deliberately annotated only a selected, balanced subset because manually labeling all 37,988 images at roughly 27 boxes each would require drawing on the order of one million bounding boxes, versus approximately 150,000 for the annotated subset; the remaining roughly 32,000 images were left as raw footage intended for future annotation or semi-supervised and self-supervised learning.

Realizing that a large pool of approximately 32,000 unlabeled images exists led directly to the central idea: a model already trained on the labeled data could be run over these unlabeled images to automatically generate labels for them, expanding the training set well beyond the original 5,593 images. This technique is called pseudo-labeling (also known as self-training), and it is the same family of idea as the 2021 synthetic self-training work already discussed in this report [4], differing mainly in that pseudo-labeling reuses the dataset's own real but unlabeled images rather than generating synthetic ones.

**Why it is attractive for LOCO specifically**: Semi-supervised methods like pseudo-labeling deliver the most benefit precisely when labeled data is scarce, which is LOCO's defining weakness. Expanding the effective training set could particularly help a small nano-tier model generalize better by providing more diverse real examples without manual annotation burden.

**The central constraint: image provenance, not the labels**: The key realization from studying the project rules is that the risk of pseudo-labeling is not that the labels are machine-generated, but where the images come from. Each of LOCO's five subsets corresponds to a distinct physical warehouse and facility, so the rule "train and fine-tune only on subsets 2, 3, and 5" effectively means "only use imagery from those three specific buildings," and subsets 1 and 4 (two other buildings) must stay untouched for final evaluation. Therefore, any pseudo-labeling is only rule-compliant if every image used can be proven to come from facility 2, 3, or 5.

**What would be safe, conditional, and forbidden**:
- Safe: pseudo-labeling any unlabeled frames that physically reside inside the subset-2, subset-3, or subset-5 image folders, since their folder location intrinsically proves their facility of origin.
- Conditional: pseudo-labeling images from LOCO's separate additional-unlabeled-data release (approximately 32,000 images) is only permissible if those images can be attributed to subsets 2, 3, or 5; it is currently undocumented whether that release is organized by subset, so it would require manual inspection of the download before use, and must be discarded if attribution cannot be established.
- Forbidden: using any image from subset 1 or subset 4, whether labeled or auto-labeled, because training on evaluation-facility imagery, even indirectly, would corrupt the final generalization measurement and violate the rules.

**Conditions for a clean implementation**: A defensible pseudo-labeling pipeline would require the following: (1) the teacher model that generates the pseudo-labels must itself have been trained only on the permitted subsets 2, 3, 5; (2) the validation holdout used for checkpoint selection must remain composed of real human annotations only, with pseudo-labeled images added to the training pool alone; (3) because LOCO is walk-through video footage, near-duplicate frames should be de-duplicated so that a pseudo-labeled frame nearly identical to a validation frame does not leak into checkpoint selection (note this only affects honesty of validation within subsets 2, 3, 5 and cannot affect the final subset 1 and 4 evaluation, which are different buildings); (4) to satisfy the project's reproducibility rule, pseudo-labels must be generated deterministically and saved to a versioned annotation file so a fresh clone reproduces the same training data.

**Honest caveats**: Pseudo-labels are least reliable exactly for the rarest classes, forklift with approximately 598 annotations and pallet truck with approximately 2,827 [3], so naive pseudo-labeling can reinforce the teacher model's own errors on the very classes most in need of help, meaning confidence thresholding and class-balanced selection would be needed. Because this is a graded submission, the interpretation of whether unlabeled facility-2, facility-3, and facility-5 images count as "subset 2, 3, 5" should be confirmed with the course instructor before relying on it.

**Status**: Pseudo-labeling is recorded here as a candidate strategy to potentially adopt in a later phase of the project, not a decision made now, and the zero-risk first step would be to check whether the permitted subset folders already contain unlabeled frames to work with.

### Data Augmentation Strategy

**What augmentation is and why it matters here**: Data augmentation means automatically creating modified copies of the training images (for example flipped, rescaled, or partially covered versions) so the model sees more variety without anyone labeling new data by hand. This matters for LOCO because it has three specific weaknesses that the right augmentations directly address: heavy occlusion (objects blocking each other in densely packed warehouse scenes), severe class imbalance (some object types appear far less often than others, for example forklift with about 598 labeled examples versus pallet with about 120,000 [3]), and variable lighting across different warehouses.

**An important expectation-setting note**: On LOCO specifically, augmentation should be viewed as a reliability and robustness tool, not a magic accuracy booster. In the 2022 re-evaluation of LOCO, the large jump in accuracy came mainly from better training settings and a better data split; adding augmentation on top contributed only a small additional gain, roughly a quarter of one percentage point [3]. Augmentation is still worth doing, but for steadier, more generalizable results rather than a dramatic score increase.

We present a structured overview of data augmentation methods and their relevance to LOCO in Table 4. Each method is mapped to the specific LOCO weakness it addresses, with practical implementation details for the Ultralytics YOLO framework.

| Method | What it does (plain language) | Which LOCO weakness it targets | Availability |
| --- | --- | --- | --- |
| **Mosaic** | Stitches four different training images into one, creating crowded scenes full of overlapping objects | Occlusion and dense small objects | Built into the Ultralytics YOLO training tool and on by default (setting `mosaic=1.0`) [19] |
| **Copy-Paste** | Copies an object from one image and pastes it into another, so rare object types can be made to appear in many more images | Class imbalance (rare classes) | Available in Ultralytics but off by default (setting `copy_paste`, recommended to turn on) [19] |
| **HSV color jitter** | Randomly shifts the color, saturation, and brightness of images (HSV stands for hue, saturation, value, the three dials that describe a color) | Variable warehouse lighting | On by default in Ultralytics (`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`) [19] |
| **Scale, shift, and horizontal flip** | Randomly zooms, moves, and mirrors images left-to-right | General robustness | On by default in Ultralytics (`scale=0.5`, `translate=0.1`, `fliplr=0.5`) [19] |
| **Random Erasing / GridMask** | Deliberately blanks out patches of the image to force the model to recognize partly hidden objects (this imitates occlusion) | Occlusion | Not built into YOLO's detection training; can be added through an add-on library called Albumentations [20] |
| **MixUp** | Blends two images together into a faint double-exposure | General regularization (reducing overfitting) | Available in Ultralytics but off by default (`mixup=0.0`); optional, can blur exact box edges [19] |
| **Rotation** | Tilts images by an angle | N/A (not recommended) | Kept off by default (`degrees=0`); see caveat below [19] |

_Table 4: Data augmentation methods and their relevance to LOCO's three main weaknesses._

Mosaic is the highest-impact augmentation and is already on by default in YOLO, so a YOLO-based approach gets strong occlusion handling for free. Copy-Paste is the most valuable lever for the rare classes (forklift and pallet truck) and should be turned on, but with a caveat: the best version of Copy-Paste cuts objects out along their exact outline, which requires a segmentation mask (a pixel-perfect object shape), and LOCO provides only bounding boxes (rectangles), not masks, so only a cruder rectangular paste is available and its benefit is smaller than in mask-based studies. Rotation should stay off because rotating a rectangular box forces the box to be redrawn larger than the object, which hurts accuracy, and warehouse objects sit upright anyway. A second caveat: the Ultralytics `erasing` setting is meant for image classification, not object detection, so real occlusion augmentation for detection must be added through Albumentations rather than that setting.

### Data Cleaning Strategy

**What data cleaning is**: Data cleaning means removing or fixing problematic images and labels before training, so the model learns from trustworthy data and the reported scores are honest.

**The most important cleaning step: removing near-duplicate frames**: LOCO images come from walk-through video footage, so many images are nearly identical to the frame just before them. If one of these near-twin images ends up in the training set while its twin is in the validation set (the small held-out slice used to pick the best model version), the model effectively sees the validation image during training, which makes the validation score look better than it really is. This is called data leakage (a technical problem where the training process accidentally peeks at the evaluation data). The standard fix is perceptual hashing (a technique that gives visually similar images a similar short fingerprint, so near-duplicates can be grouped and all but one copy removed) [21]. Note this only protects the honesty of the validation slice taken from subsets 2, 3, and 5; it cannot affect the final evaluation on subsets 1 and 4, which come from entirely different warehouses.

**Broken and empty boxes are already handled**: Bounding boxes with zero or negative size, or boxes marked as crowd regions (annotations indicating dense clusters of unlabeled objects), can confuse training. The project's existing data loader already skips these automatically, so no extra work is needed here unless the pipeline is rebuilt.

**Handling the class imbalance**: The large gap between common and rare classes is best addressed not by deleting data but by three complementary methods: augmentation that multiplies rare objects (Copy-Paste, described above), oversampling (feeding the training loop the images that contain rare classes more often than usual), and loss weighting (telling the model to pay more attention to rare or hard examples; modern YOLO models already do a version of this internally through a technique called focal loss, which automatically focuses training on the hard, easily-missed objects) [22]. Augmentation and oversampling are the most effective for the type of model used here.

**What NOT to do: do not delete the unlabeled images**: Because only a subset of LOCO is labeled, one might be tempted to delete the roughly 32,000 unlabeled images as a cleaning step. This would be a mistake. The training code never loads unlabeled images in the first place (it only opens images named in the label files), so they cause no harm and slow nothing down. More importantly, they are the raw material for the pseudo-labeling strategy described earlier in this report. Deleting them would permanently discard that opportunity for no practical benefit beyond a small amount of disk space.

### Hyperparameters and Techniques That Improve One Objective Without Hurting the Others

Beyond choosing which architecture to fine-tune, certain training settings and techniques can improve one of the project's three objectives (accuracy, parameter count, or compute cost) while leaving the other two completely unchanged. The general idea is straightforward: some techniques only change how the model is trained (for example, how the learning rate changes over time) and have no effect at all on the final model's size or speed, because the trained model that gets saved and graded is identical in structure either way; these are the safest wins. Other techniques change the model itself but in a way that removes only wasted computation rather than useful capability. This section separates genuine "improve one axis for free" techniques from methods that are commonly mistaken for free wins but actually involve a real trade-off, since telling these apart matters for a project graded on all three axes at once.

**Training-time settings that raise accuracy at no extra cost to the final model**

Table 5 presents techniques applied during the training process that can improve accuracy without changing the number of parameters or GFLOPs that the final model will have when it is evaluated.

| Technique | What it does (plain language) | Why it does not cost extra parameters or GFLOPs | Setting (if using the Ultralytics training tool) |
| --- | --- | --- | --- |
| **Training longer, with early stopping** | Trains for more passes over the data (epochs, which means complete iterations through the entire training dataset), but automatically stops once the accuracy score on the validation set (the held-out slice used to pick the best checkpoint, which is the best trained model snapshot saved during training) stops improving for a set number of epochs (patience, the number of epochs to wait before stopping). Time is not wasted once the model plateaus | The final saved model has the same architecture and size no matter how many epochs it took to train | `epochs`, `patience` [23] |
| **Cosine learning-rate schedule with warmup** | Instead of using one fixed learning rate (the step size used to update the model's weights during training) throughout, the learning rate follows a smooth curve, starting low, rising, then gradually decreasing to a very small value by the end. This tends to find a better final set of weights | Training only changes which numbers the weights end up as, not how many weights the model has or how many operations it performs at inference time (the moment when a trained model processes an image to make predictions) | `cos_lr=True`, `warmup_epochs` [23][24] |
| **Exponential Moving Average (EMA) of weights** | Instead of saving only the very last set of weights from training, the tool keeps a running smoothed average of the weights across recent training steps and saves that average as the final model. This is typically more accurate and stable than the raw last-step weights | The averaged weights form a model with the exact same architecture and size as the un-averaged one, just better-tuned numbers inside it | Applied automatically by the Ultralytics training tool by default; no setting needed [23] |
| **Closing mosaic augmentation for the final epochs** | Mosaic (an augmentation already described earlier in this report that stitches four images into one) is turned off for roughly the last 10 epochs of training so the model finishes learning on realistic, single, natural-looking images rather than the artificial four-in-one composites | This only changes what images are shown near the end of training, not the model's structure | `close_mosaic=10` (already the Ultralytics default) [23] |
| **Knowledge distillation** | A larger, more accurate "teacher" model is trained or obtained first; the small model being kept for submission (the "student") is then trained to match both the correct answers and the teacher's softer, more informative predictions (confidence scores that are less sharply peaked toward one class). This typically produces a more accurate small model than training it alone | The teacher model is only used during training and is discarded afterward. The final saved and graded model is only the student, so its parameter count and GFLOPs are unchanged. Training does take longer and needs more memory, since the teacher must also run during training, but this cost disappears once training is finished | `distill_model` (path to the teacher's weights file) and `dis` (how strongly to weigh the teacher's guidance), confirmed as a real built-in feature of the Ultralytics training tool [25] |

_Table 5: Training-time techniques that can raise accuracy without changing the final model's parameter count or GFLOPs._

Most of these techniques are automatic defaults or simple settings in the Ultralytics training tool (the same tool that provides the pretrained YOLO weights discussed earlier in this report), so adopting them mainly means using that tool's own training command rather than reimplementing training from scratch. One technique that is sometimes claimed to be a similar free win, called label smoothing (softening the correct-answer target slightly instead of demanding one hundred percent confidence in the true label), was checked directly against the Ultralytics tool's own documented settings and is not actually available as a setting for object detection training in that tool. Label smoothing is therefore left out of Table 5 rather than presented as available; it would need custom training code to use here, which is extra engineering effort, not a free setting.

**Two things that LOOK like free wins but are not**

Test-Time Augmentation (TTA) is a technique where the model is shown several altered copies of the same image at prediction time (for example flipped or resized versions) and its guesses are combined, typically averaging the predictions or taking the maximum confidence, to produce a final prediction. TTA can raise accuracy, but it requires running the model two to three times or more per image, which increases the total count of GFLOPs (floating-point operations per image) at the exact moment this project measures GFLOPs for grading. Therefore, TTA does not satisfy "improve one objective without hurting the others" and should not be used for a graded submission [26].

Increasing the input image resolution (the setting that controls how large an image is before the model processes it) can raise accuracy because the model sees finer detail in the larger representation. However, the amount of computation a model performs grows substantially as resolution increases; specifically, doubling the image width and height roughly quadruples the GFLOPs. This directly increases the total GFLOPs count, so it is a genuine trade-off between accuracy and compute cost, not a free improvement, and should be treated as a deliberate design choice rather than an easy win.

**Reducing parameters or GFLOPs without hurting accuracy**

**Fusing convolution and batch normalization layers, the strongest confirmed lever here**: A trained neural network often contains a "batch normalization" step after each main computing layer (a small extra calculation that keeps the numbers flowing through the network well-scaled during training). Batch normalization adjusts and scales activations (the outputs flowing from one layer to the next) to have a mean close to zero and a standard deviation close to one, which helps the model train more stably. Once training is finished, this extra step can be mathematically folded directly into the main layer's own numbers, producing a model that computes the exact same result with fewer separate operations. This process is called fusing, and it is done automatically by the Ultralytics tool when a model is exported, or manually by calling a fuse function. This project's GFLOPs measurement (in `metrics/efficiency.py`) counts the actual operations the model performs when it processes one image, so fusing these layers together, which removes real operations from that count, will show up as a real reduction in the graded GFLOPs number, with mathematically identical output and therefore no accuracy change. This is a genuine, verified win for this specific project.

**A correction worth highlighting: quantization does not actually help this project's graded numbers**: Quantization is a common technique of converting the model's numbers from a higher-precision format to a lower-precision one, for example from 32-bit floating-point to 8-bit integer numbers, to make the model smaller and faster to run. This is often recommended as a way to shrink a model and reduce its real-world running latency (the time it takes to process one image from input to output). However, this project's parameter count is measured by simply counting how many individual numbers (weights) the model contains, regardless of what precision those numbers are stored in. The GFLOPs count is measured by counting how many mathematical operations the model performs, also regardless of numeric precision. Quantization changes neither of those counts: it produces the exact same number of weights and the exact same number of operations, just stored and computed in a smaller data format. This project's own evaluation script explicitly labels latency as informational and not part of grading. Therefore, for this project, quantization is not a useful lever for either of the two efficiency objectives that are actually graded, even though it is genuinely useful in many other contexts.

**Structured pruning, a real but costly trade-off**: Pruning means identifying and permanently removing the least useful parts of a trained network (specific channels or filters, the internal computing units within a layer) to make it smaller. Pruning does genuinely reduce both the parameter count and the GFLOPs, since the removed parts are truly gone from the model. However, removing parts of a trained network typically hurts accuracy, and recovering that lost accuracy usually requires additional training using the knowledge distillation technique described above, using the original, unpruned model as the teacher. Pruning is a real technique worth knowing about, but it is significant extra engineering work with its own accuracy risk, unlike the fusing technique above, so it is a deliberate trade-off to weigh rather than an automatic recommendation [27].

**Choosing a smaller pre-defined model variant**: The nano-tier models already discussed in this report (YOLOv8n, YOLOv9-t, and so on) already apply this idea internally; their smaller size compared to the "s" (small) versions of the same architecture family comes from using narrower and shallower internal building blocks throughout the network. This is not a separate technique to add on top; it is already reflected in the architecture comparison presented earlier in this report.

### Cross-Facility Generalization: A Problem Discovered During Training, and Candidate Fixes

**Why this section exists**: the sections above were written before any model had actually been trained. Once real training results were available, a concrete problem emerged that this earlier research had not anticipated: each of LOCO's five subsets is a physically distinct warehouse facility, not a random sample of the same facility, so a model trained only on subsets 2, 3, and 5 can score well on a validation slice drawn from those same three facilities while still performing much worse on subset 1 or 4, which come from facilities it has never seen. This was confirmed directly with real numbers rather than assumed: models trained on two of the three permitted subsets and validated on the entire third, held-out subset lost more than half their accuracy compared to the same models validated on a familiar-facility split, for example one model falling from 0.4396 mAP@0.5 to 0.1573 mAP@0.5. This section documents further research conducted specifically in response to that discovery, covering techniques for improving generalization to an unseen facility and whether any architectural choice is documented to help with this specific problem.

**Heavier color and lighting augmentation was already tried, with limited effect on the real problem**: raising the strength of HSV augmentation (already described in Table 4) improved accuracy on the familiar-facility validation split by a modest but real amount across four models tested (gains of 0.0146 to 0.0473 mAP@0.5), but in the one direct comparison run so far, the same intervention closed only a small fraction of the gap on a genuinely unseen facility (0.0027 mAP@0.5, against a standard-augmentation gap of 0.2823). This result on its own matches the wider literature: one study on synthetic-to-real detector training found that stronger Mosaic and MixUp augmentation raised accuracy substantially [28], but augmentation of this kind is generally documented as addressing data scarcity and overfitting rather than the structural mismatch between visually different environments, so a large in-domain gain alongside a small out-of-domain gain, which is exactly the pattern found here, is the expected outcome rather than a surprising one.

**Domain-adversarial training is a real, zero-inference-cost technique, but does not fit this project's rules cleanly**: this technique adds a second small network branch during training whose job is to guess which source domain (in this case, which facility) an image came from; the main detector is trained to make that guess as wrong as possible, which pushes it toward learning features that do not depend on which facility produced the image. This is a documented, real technique for object detection specifically, not only for image classification [29], and because the extra branch is only used during training and is discarded afterward, it adds no parameters or GFLOPs to the final graded model. The difficulty is that this technique needs example images, even unlabeled ones, from the domain it is trying to generalize toward, and this project's rules forbid using subsets 1 and 4 for anything except the one-time final evaluation. Using one of the permitted subsets as a stand-in "target domain" during training would not be a sound substitute, since it is not actually the domain the model will finally be judged on, so this technique is noted here as a real option in general but not recommended for this specific project.

**Batch normalization recalibration (AdaBN) is a close conceptual fit, but faces the same rule constraint**: batch normalization layers (already discussed in the efficiency section above) keep a running record of the typical scale of the data they have seen. AdaBN is a documented technique where, after normal training finishes, these running statistics are recomputed using unlabeled images from a new target domain, while every trained weight is left untouched [30][31]. Because it changes no weights and adds no new ones, it is a zero-cost technique for both of this project's efficiency objectives. As with domain-adversarial training above, this method's real intended use case needs unlabeled images from the actual facility being adapted to, which for the final evaluation would mean subsets 1 or 4, not permitted outside the single final evaluation run. It remains a reasonable technique to know about, and could be evaluated in the more limited sense of recalibrating on a permitted subset's own unlabeled images as a controlled experiment, but it would not represent the technique's real intended benefit for this project's actual held-out facilities.

**Weight averaging ("model soups") is the strongest fit found: real evidence, zero cost, and no rule conflict**: this technique trains several versions of the same architecture, for example on different combinations of the permitted subsets, and then averages their weights together directly into a single set of weights, rather than running multiple models and combining their predictions at inference time. The averaged model has exactly the same parameter count and GFLOPs as any one of the individual models that went into it, so it is a genuine zero-cost technique for this project's efficiency objectives. The original model soups paper reports a real, specific finding directly relevant here: combining models by averaging their predictions (true ensembling) tends to win when tested on data similar to what was trained on, but averaging their weights into one model (souping) tends to win specifically when tested on data that looks different from training, which is a close match for this project's exact situation of training on three familiar facilities and being judged on two unfamiliar ones [32]. Unlike the two techniques above, souping needs no images from the unseen facility at all, so it does not conflict with the project's rule against using subsets 1 and 4 before the final evaluation. This is judged the most promising untried technique found in this later round of research and is a strong candidate for the enhancement phase of this project.

**Was any lightweight architecture family found to generalize better across visual domains specifically, rather than just scoring higher on one benchmark?** This question was researched directly, and the honest answer is that the published evidence is thin. A multi-domain benchmark spanning YOLO versions 5 through 11 across 33 datasets exists, but it measures accuracy within each domain separately rather than the size of the gap when a model trained on one domain is tested on another [33]. A study on fruit detection across different camera sensors found that YOLOv9 handled the sensor change better than some other versions tested, but this is a single applied study on one kind of domain shift, not a controlled comparison built to isolate the cause [34]. A broader 2025 study across many vision models found something worth taking seriously here: measures of a model's capacity (roughly, how large or expressive it is) showed no real correlation with how much accuracy it lost under domain shift, meaning a smaller model is not automatically expected to generalize better or worse than a larger one purely because of its size [35]. Put together, there is no dependable evidence pointing to any one of this project's candidate nano architectures as inherently better suited to the facility-generalization problem than the others; the improvements found in this project's own real experiments (heavier augmentation, and the still-untried weight averaging) look like a more solidly evidenced path forward than switching architecture on the basis of a generalization claim the literature does not actually support yet.

**Summary of this later research round**: Table 6 collects the techniques covered above for quick comparison.

| Technique | Real evidence found | Adds inference cost | Fits this project's subset rules |
| --- | --- | --- | --- |
| Heavier HSV augmentation | Yes, already tested directly in this project | No | Yes, already in use |
| Domain-adversarial training | Yes, for object detection specifically [29] | No | Not cleanly; needs target-domain images |
| AdaBN (batch norm recalibration) | Yes, well documented [30][31] | No | Not cleanly; needs target-domain images |
| Weight averaging ("model soups") | Yes, with a finding specific to out-of-domain testing [32] | No | Yes, no unseen-facility images needed |
| Switching to a different architecture family for better generalization | No dependable evidence found either way [33][34][35] | Varies | N/A, not recommended on generalization grounds |

_Table 6: Candidate generalization techniques researched after the facility-based accuracy gap was discovered in real training results, compared for evidence quality, inference cost, and compatibility with the project's rule against using subsets 1 and 4 before the final evaluation._

### General Feature Transferability: Training Methods and Architectural Properties

**Why this section exists**: the section above researched techniques aimed specifically at this project's facility-to-facility generalization gap. This section asks a broader question prompted by the same underlying concern: independent of facility-specific fixes, are there known training methods or architectural properties that generally produce visual features which transfer well to a dataset a model has never seen, in computer vision detection and classification more broadly? This research was conducted separately and is reported honestly, including where the literature turned out to be thin or where an initial source needed correction after checking it directly.

**Self-supervised pretraining produces real evidence of better transfer, but is not directly usable at this project's model scale**: methods that train a backbone on unlabeled images using a proxy task (matching augmented views of the same image, or reconstructing masked patches) rather than class labels, such as DINO, DINOv2, SimCLR, and masked autoencoders, are documented to transfer well to distant, previously unseen domains, including one report of DINOv2 features transferring to medical and industrial images it was never trained on [36], and a separate study finding a self-supervised backbone outperformed standard supervised ImageNet pretraining on a downstream medical imaging task [37]. The practical difficulty is that these results come from pretraining runs on large amounts of unlabeled data using backbones far larger than this project's roughly 2 to 4 million parameter budget; there is no realistic way to reproduce that pretraining from scratch within this project's time and compute constraints, and the project's existing checkpoints already start from a supervised, COCO-pretrained YOLO model rather than any of these self-supervised backbones. The one practical bridge is distillation, covered next.

**Distilling from a larger teacher model is a genuine, zero-inference-cost technique, though the direct evidence found is not detection-specific**: knowledge distillation, already discussed earlier in this report as a general accuracy technique (Table 5), has a documented variant aimed specifically at improving generalization rather than only matching in-domain accuracy. One paper verified directly for this report, "Embracing the Dark Knowledge: Domain Generalization Using Regularized Knowledge Distillation," shows that training a small student model to match a larger teacher's softer predictions, combined with an added regularization term, measurably improves how well the student generalizes to new domains [39]. This evidence comes from image classification, segmentation, and reinforcement learning experiments, not object detection specifically, so applying it here would be a reasonable extension by analogy rather than a directly proven result for this project's exact task. Because the teacher model is only used during training and discarded afterward, this technique would add nothing to the final model's parameter count or GFLOPs, matching the same "free win" structure as the training-time techniques in Table 5.

**A concrete, directly actionable finding: fine-tuning from a checkpoint pretrained on a larger, more class-diverse detection dataset**: Objects365 is a detection dataset with roughly 600,000 images across 365 object categories, substantially larger and more class-diverse than COCO's 80 categories. A checkpoint pretrained on Objects365 has been reported to transfer to downstream fine-tuning noticeably better than one pretrained on standard ImageNet-scale data, by a margin of several accuracy points on COCO itself [40]. This project's own tooling was checked directly for this report rather than taken on faith: Ultralytics does publish an Objects365-pretrained checkpoint for YOLO26n specifically, one of this project's four shortlisted architectures, confirmed directly against Ultralytics' own documentation [41]. This means a real, low-effort experiment is available: fine-tune from the Objects365-pretrained YOLO26n checkpoint instead of the standard COCO-pretrained one already used throughout this project, and compare the result on the same validation and facility-holdout splits already established. This is noted here as a concrete candidate for the enhancement phase, not yet tried.

**Vision Transformer backbones are not indicated as an improvement at this project's small model scale**: general-purpose Vision Transformer (ViT) architectures are sometimes described as producing more broadly transferable features than convolutional networks, but this claim was checked specifically at small model scale rather than accepted generally, since most published comparisons use much larger transformer models. The evidence found points the other way at small scale: convolutional architectures are documented to outperform similarly-sized Vision Transformers when pretraining data is limited, with Vision Transformers only pulling ahead once both the model and its pretraining dataset are scaled up substantially [42]. This supports staying with the convolutional and hybrid-attention nano architectures already used in this project rather than treating a transformer-based detector as a generalization upgrade.

**A correction worth recording**: an initial source suggested that pretraining dataset diversity, separate from architecture choice, was the dominant factor in transfer performance. Checking the actual paper directly for this report found that this was not an accurate description of its finding. The paper, "Diverse ImageNet Models Transfer Better," in fact studies the diversity of the features a model learns from a single dataset (achieved by combining self-supervised and supervised training objectives together), not the diversity of the pretraining dataset itself [43]. Its real finding connects back to the self-supervised and distillation points above rather than standing as separate evidence about dataset size or diversity, and is recorded here as a correction rather than repeated as originally summarized.

**Normalization choices have a documented, if costly, connection to domain robustness**: standard batch normalization is documented to be sensitive to shifts between the data distribution seen during training and the one seen afterward, since its normalization statistics are computed per training batch and carried forward unchanged at inference time; batch-independent alternatives such as group normalization are documented to hold up better under this kind of shift [30]. Changing an existing model's normalization layers is a real architectural modification, not a training-time setting, so this is recorded as a known but comparatively costly lever rather than a quick win.

**Benchmarks built specifically to measure feature transferability exist, but mostly report on much larger models**: the Visual Task Adaptation Benchmark (VTAB) evaluates a model's learned features across many unrelated downstream tasks at once, which is a closer match to "general transferability" than any single-dataset accuracy number [44][45]. However, published VTAB results concentrate on large backbones; results at this project's nano parameter scale are not well represented in the literature that was found. This is recorded honestly as a gap rather than a finding, consistent with this project's practice of not overstating evidence that is not actually there.

Table 7 summarizes this section's findings.

| Technique | Real evidence found | Practical at this project's model scale | Inference cost |
| --- | --- | --- | --- |
| Self-supervised pretraining from scratch (DINO, SimCLR, MAE) | Yes, but for far larger backbones | No, not reproducible here directly | N/A |
| Distillation from a larger teacher for generalization | Yes, but not detection-specific | Yes | Zero |
| Fine-tuning from an Objects365-pretrained checkpoint (YOLO26n) | Yes, confirmed directly against Ultralytics' own documentation | Yes, a drop-in checkpoint swap | Zero |
| Vision Transformer backbone as a generalization upgrade | Evidence points against it at small scale | Not indicated | N/A |
| Dataset diversity as a factor separate from architecture | Original source misread; real finding is about within-model feature diversity | Connects to distillation/self-supervision above | N/A |
| Batch-independent normalization (e.g. group normalization) | Yes | Yes, but requires real architectural changes | Zero |

_Table 7: Techniques researched for general feature transferability, separate from the facility-specific techniques in Table 6, with an honest record of which claims held up under direct verification._

## Implementation Considerations

This section records the main practical points that must be handled when moving from research to building the improved detector.

### Bridging a YOLO Model to the Evaluation Harness (a "Wrapper")

**The situation**: This project's grading code was built around torchvision (the official model library that comes with PyTorch, the deep-learning toolkit this project uses). The provided baseline model, Faster R-CNN, is a torchvision model, so the grading code expects any model it scores to accept its input and return its output in torchvision's specific format. Concretely, the accuracy grader hands the model a list of images and expects back, for each image, a small labeled package containing three parts: boxes (the rectangles the model found), labels (which class each rectangle is), and scores (how confident the model is about each one).

**Why a YOLO model does not fit directly**: A YOLO model is made by a different library (Ultralytics), and although it performs the same object-detection job, it packages its input and output in its own format rather than torchvision's. If a YOLO model were handed to the grading code unchanged, the grader would look for the torchvision-style package and not find it in the expected shape, so the measurement would fail. The project rules forbid changing the evaluation code to fix this. Therefore the solution is a wrapper (a small piece of code that wraps around the YOLO model and translates its output into the exact torchvision-style package the grader expects), leaving the grading code untouched.

**The key reassurance: the wrapper does not affect any of the three graded objectives**: Written correctly, the wrapper is a transparent translator, not a way to change the scores. It adds no learnable weights of its own, so the parameter count stays exactly equal to the YOLO model's own count. It performs only lightweight data reshaping, not the heavy arithmetic that GFLOPs counts, so the GFLOPs figure stays equal to the YOLO model's own forward-pass cost (as long as the wrapper runs the model just once per image, with no repeated passes). It faithfully relays the model's real predictions, so the accuracy score reflects the YOLO model's true performance. The wrapper cannot inflate any of the three numbers.

**Three details that must be correct, or the measured accuracy will be wrong**: First, the class numbering must be mapped correctly, since YOLO numbers its classes starting from 0 while the project's ground-truth labels start from 1; a mismatch makes every prediction appear to be the wrong class and collapses the accuracy score. Second, the predicted box coordinates must be scaled back to the original image's real pixel positions, since the model works on a resized copy of the image; if this is skipped, the boxes will not line up with the true boxes. Third, the input resolution the wrapper feeds the model (how large the image is made before the model processes it) directly sets the GFLOPs that get graded, so it is a deliberate design choice and not an afterthought. A helpful note is that the newest YOLO models (for example YOLO26) are NMS-free (they produce final detections directly, without a separate cleanup step called non-maximum suppression that older detectors run afterward), which slightly simplifies the wrapper.

### Starting Points for Epochs and Learning Rate

**Two settings we have not yet fixed**: Two of the most important training settings are the number of epochs (an epoch is one complete pass of the training process over the whole training dataset) and the learning rate (the size of the adjustment the training process makes to the model's internal numbers at each step; too large and it overshoots, too small and it learns very slowly). Because the model is fine-tuned (started from weights already trained on a large general dataset, then further trained on our data) on a relatively small dataset, the two risks are training too little and training too much (memorizing the small training set instead of learning general patterns, which is called overfitting).

**Epochs**: The practical answer to both risks is to allow many epochs but combine them with early stopping (automatically halting once the accuracy on the validation set, the held-out slice used to judge progress, stops improving for a set number of epochs). A reasonable starting point is roughly 100 to 150 epochs with an early-stopping patience of about 20 to 30 epochs, letting the validation curve decide the actual stopping point rather than fixing it in advance. The standard Ultralytics default is 100 epochs.

**Learning rate**: When fine-tuning from pretrained weights, the learning rate should be modest, so the useful patterns already learned on the large general dataset are gently refined rather than overwritten. The Ultralytics training tool offers an automatic setting (`optimizer='auto'`) that selects a sensible starting learning rate and optimization method for the dataset, which is a safe default to begin with. A common manual starting point is an initial learning rate near 0.01 when using the SGD optimizer (a standard training method), or near 0.001 when using the AdamW optimizer (another common method that often suits small datasets), paired with the cosine schedule and warmup described earlier in this report (which smoothly raise the rate at the start and lower it toward the end). For reference, the provided baseline uses a learning rate of 0.005, the same order of magnitude.

**Batch size and a caution**: The provided baseline uses a small batch size of 4 (the number of images processed together in one step, kept small here to fit in limited memory). On a graphics processing unit (GPU, the specialized hardware that trains these models quickly, available for free on hosted services such as Google Colab or Kaggle as the project README suggests), a nano-sized YOLO can typically use a larger batch such as 16, which trains faster and more stably; if the batch size is raised substantially, the learning rate is usually raised proportionally. Note that the provided configuration file values (20 epochs, learning rate 0.005, batch size 4) are tuned for the torchvision baseline and do not transfer directly to YOLO fine-tuning, which uses the Ultralytics tool's own settings. All of these values are starting points to be tuned on the subset-2, 3, and 5 validation holdout, not final choices.

### Open Questions Worth Confirming Before Building

A small number of points are genuinely ambiguous in the project rules and are worth confirming with the course instructor before committing significant effort, so that the plan rests on agreed assumptions:

- Whether any fine-tuned architecture (such as a YOLO model) is acceptable, or whether the intended task is specifically to improve the provided Faster R-CNN model. The rules allow fine-tuned pretrained models and compare submissions purely by their three measured numbers, which strongly suggests any architecture is allowed, but because the entire plan rests on this, a one-line confirmation is prudent.
- What "reproduce your final reported metrics when cloned and rerun" requires in practice: re-running the evaluation on the submitted trained weights (which is exactly repeatable), or re-running the whole training process from scratch (which can vary slightly between machines and runs).
- Whether the GFLOPs figure may reflect the chosen model's own input resolution (for example 640 by 640 pixels), or whether a fixed evaluation resolution is required, since input resolution directly changes the graded GFLOPs.
- Whether pseudo-labeling the unlabeled images from facilities 2, 3, and 5 counts as permitted use of "subsets 2, 3, and 5" (already discussed earlier in this report).

## Conclusion

The nano-tier YOLO family (YOLOv8n, YOLO11n, YOLOv12n, and the 2026 YOLO26n) emerges as the best-supported short list for this project's three-way optimization objective. All models in this family are far smaller and computationally cheaper than the baseline while providing a proven path to accuracy: YOLOv8n has already been independently verified to achieve 66.1% mAP@0.5 on LOCO, exceeding the baseline by nearly 41 percentage points [7]. This represents concrete evidence that the nano tier can support both accuracy and efficiency goals simultaneously. The 2026 YOLO26n reports an even stronger balance of the three objectives on paper and uses the same tooling, making it the leading candidate to validate, while YOLOv8n remains the proven, already-verified fallback.

YOLOv9-t, YOLOv10n, YOLO11n, and YOLOv12n represent a natural next research step precisely because no published LOCO-specific numbers exist for them yet. Fine-tuning one of these models would generate a genuinely new data point rather than a replication of prior work, advancing the research landscape. Two key gaps remain in the literature: DMZoomNet's exact LOCO numbers and the 2025 improved-split paper's detailed results for YOLOv9 and YOLOv10 on LOCO were both behind publisher paywalls and could not be confirmed [6][8]. Requesting these numbers directly from the papers' authors would be worth doing if higher confidence figures are needed before selecting a final architecture.

## Bibliography

[1] Mayershofer, C., Holm, D.-M., Molter, B., Fottner, J., "LOCO: Logistics Objects in Context," in _2020 19th IEEE International Conference on Machine Learning and Applications (ICMLA)_, pages 612 to 617, 2020. Available at: https://ieeexplore.ieee.org/document/9356269/

[2] "loco," GitHub repository, tum-fml. Available at: https://github.com/tum-fml/loco

[3] Savas, R., Hinckeldeyn, J., "Critical Evaluation of LOCO dataset with Machine Learning," arXiv:2209.13499, 2022. Available at: https://arxiv.org/abs/2209.13499

[4] "Improving Visual Object Detection Using Synthetic Self-Training," _Logistics Journal: Proceedings_, 2021. Available at: https://www.logistics-journal.de/archive/proceedings/2021/5428

[5] Khalfallah, S., Bouallegue, M., Bouallegue, K., "Object detection for autonomous logistics: A YOLOv4 tiny approach with ROS integration and LOCO dataset evaluation," _Engineering Proceedings_, 67(1), 2024. Available at: https://www.researchgate.net/publication/384917200

[6] Clavero, C., Patricio, M.A., Garcia, J., Molina, J.M., "DMZoomNet: Improving Object Detection Using Distance Information in Intralogistics Environments," _IEEE Transactions on Industrial Informatics_, 20(7), pages 9163 to 9171, 2024.

[7] Tadjine, C., Ouafi, A., Taleb-Ahmed, A., El Hillali, Y., "Class-Specific Dataset Splitting for YOLOv8: Improving Real-Time Performance in NVIDIA Jetson Nano for Faster Autonomous Forklifts," in _Proceedings of the 14th International Conference on Pattern Recognition Applications and Methods (ICPRAM 2025)_, pages 788 to 793, 2025. Available at: https://www.scitepress.org/Papers/2025/133087/133087.pdf

[8] Tadjine, C., Ouafi, A., Taleb-Ahmed, A., El Hillali, Y., Rivenq, A., "Object detection based on Logistic Objects in Context (LOCO) dataset: an improved dataset split and performance on NVIDIA Jetson Nano," _Journal of Real-Time Image Processing_, 22(2), article 98, 2025. Available at: https://link.springer.com/article/10.1007/s11554-025-01673-3

[9] "LeYOLO: Lightweight, Scalable and Efficient CNN Architecture for Object Detection," arXiv:2406.14239. Available at: https://arxiv.org/pdf/2406.14239

[10] "PaddleDetection," GitHub repository, PaddlePaddle. Available at: https://github.com/PaddlePaddle/PaddleDetection

[11] "NanoDet," GitHub repository, RangiLyu. Available at: https://github.com/RangiLyu/nanodet

[12] "YOLOv9," Ultralytics Docs. Available at: https://docs.ultralytics.com/models/yolov9

[13] "YOLOv10," Ultralytics Docs. Available at: https://docs.ultralytics.com/models/yolov10

[14] "YOLO11," Ultralytics Docs. Available at: https://docs.ultralytics.com/models/yolo11

[15] "YOLOv8," Ultralytics Docs. Available at: https://docs.ultralytics.com/models/yolov8

[16] "YOLOv12," arXiv:2502.14740, 2025. Available at: https://arxiv.org/pdf/2502.14740

[17] Lyu, C. et al., "RTMDet: An Empirical Study of Designing Real-Time Object Detectors," arXiv:2212.07784, 2022. Available at: https://arxiv.org/pdf/2212.07784

[18] "RT-DETRv2," arXiv:2407.17140, 2024. Available at: https://arxiv.org/pdf/2407.17140

[19] "YOLO Data Augmentation," Ultralytics Docs. Available at: https://docs.ultralytics.com/guides/yolo-data-augmentation

[20] "GridMask Data Augmentation," ResearchGate. Available at: https://www.researchgate.net/publication/338569713_GridMask_Data_Augmentation

[21] "Data leakage from near-duplicate frames in video-derived datasets," arXiv:2511.13944. Available at: https://arxiv.org/html/2511.13944

[22] "Addressing class imbalance in object detection," arXiv:2403.07113. Available at: https://arxiv.org/html/2403.07113v1

[23] "Model Training Tips and Best Practices," Ultralytics Docs. Available at: https://docs.ultralytics.com/guides/model-training-tips

[24] "Configuration," Ultralytics Docs. Available at: https://docs.ultralytics.com/usage/cfg

[25] "Knowledge Distillation," Ultralytics. Available at: https://www.ultralytics.com/guides/knowledge-distillation

[26] "Test-Time Augmentation (TTA)," Ultralytics Docs. Available at: https://docs.ultralytics.com/yolov5/tutorials/test-time-augmentation

[27] "A Novel Compression Framework for YOLOv8," arXiv:2509.12918, 2025. Available at: https://arxiv.org/abs/2509.12918

[28] "Synthetic-to-Real Object Detection using YOLOv11," arXiv:2509.15045, 2025. Available at: https://arxiv.org/html/2509.15045v1

[29] "Training Domain-invariant Object Detector Faster," arXiv:2105.14693, 2021. Available at: https://arxiv.org/pdf/2105.14693

[30] "Adaptive Batch Normalization for practical domain adaptation," _Pattern Recognition_, ScienceDirect. Available at: https://www.sciencedirect.com/science/article/abs/pii/S003132031830092X

[31] "adabn-pytorch," GitHub repository, sainatarajan. Available at: https://github.com/sainatarajan/adabn-pytorch

[32] Wortsman, M. et al., "Model Soups: Averaging Weights of Multiple Fine-tuned Models Improves Accuracy Without Increasing Inference Time," arXiv:2203.05482, 2022. Available at: https://arxiv.org/pdf/2203.05482

[33] "ODverse33: Is the New YOLO Version Always Better? A Multi Domain benchmark from YOLO v5 to v11," arXiv:2502.14314, 2025. Available at: https://arxiv.org/html/2502.14314v2

[34] "Comprehensive Performance Evaluation of YOLOv12, YOLO11, YOLOv10, YOLOv9 and YOLOv8 on Detecting and Counting Fruitlet in Complex Orchard Environments," arXiv:2407.12040, 2024. Available at: https://arxiv.org/pdf/2407.12040

[35] "A Guide to Robust Generalization: The Impact of Architecture, Pre-training, and Optimization Strategy," arXiv:2508.14079, 2025. Available at: https://arxiv.org/html/2508.14079v1

[36] "DINOv2-Based Approaches," Emergent Mind. Available at: https://www.emergentmind.com/topics/dinov2-based-approaches

[37] "Self-supervised pretraining for medical image classification," PMC. Available at: https://pmc.ncbi.nlm.nih.gov/articles/PMC11300406/

[38] Zhou, X., Koltun, V., Krähenbühl, P., "Simple Multi-Dataset Detection," arXiv:2102.13086, 2021. Available at: https://arxiv.org/pdf/2102.13086

[39] Wang, Y., Li, H., Chau, L.-p., Kot, A.C., "Embracing the Dark Knowledge: Domain Generalization Using Regularized Knowledge Distillation," arXiv:2107.02629, 2021. Available at: https://arxiv.org/abs/2107.02629

[40] Shao, S. et al., "Objects365: A Large-Scale, High-Quality Dataset for Object Detection," in _Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)_, 2019. Available at: https://openaccess.thecvf.com/content_ICCV_2019/papers/Shao_Objects365_A_Large-Scale_High-Quality_Dataset_for_Object_Detection_ICCV_2019_paper.pdf

[41] "Objects365 Dataset," Ultralytics Docs. Available at: https://docs.ultralytics.com/datasets/detect/objects365/

[42] Touvron, H. et al., "Training data-efficient image transformers & distillation through attention," in _Proceedings of the 38th International Conference on Machine Learning (ICML)_, 2021. Available at: https://proceedings.mlr.press/v139/touvron21a/touvron21a.pdf

[43] Nayman, N., Golbert, A., Noy, A., Ping, T., Zelnik-Manor, L., "Diverse Imagenet Models Transfer Better," arXiv:2204.09134, 2022. Available at: https://arxiv.org/pdf/2204.09134

[44] Zhai, X. et al., "A Large-Scale Study of Representation Learning with the Visual Task Adaptation Benchmark," Available at: https://openreview.net/pdf?id=BJena3VtwS

[45] Kolesnikov, A. et al., "Big Transfer (BiT): General Visual Representation Learning," in _European Conference on Computer Vision (ECCV)_, 2020. Available at: https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123500477.pdf

[28] "YOLO26," Ultralytics Docs. Available at: https://docs.ultralytics.com/models/yolo26

[29] "YOLOv13: Real-Time Object Detection with Hypergraph-Enhanced Adaptive Visual Perception," arXiv:2506.17733, 2025. Available at: https://arxiv.org/abs/2506.17733
