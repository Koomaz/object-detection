# Laptop and Phone Detection: YOLO26m vs RF-DETR Medium

Educational project for the "Introduction to AI" course: fine-tuning and comparing two detectors
on a custom 2-class dataset — `laptop` and `cell phone`.

## What Was Done

1. **Annotation.** 200 photos were pre-annotated with the **Grounding DINO** model
   (`batch_grounding.py`); the result is `results/grounding/coco_preannotation.json`.
   The annotations were then reviewed and refined manually (`instances_Train1.json`, `instances_Train2.json`).
2. **Dataset preparation.** `prepare_dataset.py` converts the COCO annotations to YOLO format
   and splits the data 70/15/15 (seed=42).
3. **Annotation QA.** `verify_mapping.py` checked that `file_name ↔ bbox` are consistent
   (the file exists, image dimensions match the JSON, boxes do not extend beyond the frame).
4. **Training.** Two models, two runs each (without and with augmentations).
5. **Evaluation.** Comparison by validation mAP + qualitative comparison of predictions
   on the test set (`results/yolo/`, `results/detr/`, `results/*_detections.csv`).

## Dataset

| Split | Images | Laptop | Cell phone | Total boxes |
|---|---|---|---|---|
| train | 138 | 199 | 128 | 327 |
| valid | 29 | 28 | 29 | 57 |
| test | 31 | 40 | 22 | 62 |
| **total** | **198** | **267** | **179** | **446** |

- Format: YOLO (`label` — `class cx cy w h`, normalized coordinates).
- Original photos are 5712×4284 (smartphone). In the repository, images are re-encoded
  to a long edge of 1600 px to keep the repository size reasonable
  (`_build/make_light_dataset.py`); the annotations remain unchanged because the coordinates are normalized.
- `dataset/data.yaml` — config with relative paths.

## Models and Configurations

| | YOLO26m | RF-DETR Medium |
|---|---|---|
| Base | ultralytics `yolo26m.pt` | `rf-detr-medium.pth` (DINOv2 encoder) |
| Script | `train_yolo.py` | `train_rfdetr.py` |
| Epochs | 60 (patience=20) | 40 |
| Batch / LR | 8 / 5e-4 (AdamW) | 4 / 1e-4 (AdamW) |
| Resolution | 640 | 576 |
| Augmentations (`_aug` run) | mosaic, mixup, HSV, affine (deg 20, scale 0.7), erasing 0.3, close_mosaic=20 | built-in RF-DETR augmentations + `scale_jitter` |
| Freezing | freeze=10 | — |

## Results (Validation, 29 Images / 57 Boxes)

| Model | Run | Epochs | Best epoch | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|---|---|
| YOLO26m | no aug. (`yolo26m_ft-3`) | 35 | 25 | 0.733 | 0.457 | 0.729 | 0.704 |
| YOLO26m | with aug. (`yolo26m_ft_aug`) | 41 | 21 | 0.878 | **0.538** | 0.776 | 0.882 |
| RF-DETR Medium | no aug. (`rfdetr_medium_ft`) | 40 | 15 | 0.928 | 0.865 | 0.930 | 0.896 |
| RF-DETR Medium | with aug. (`rfdetr_medium_ft_aug`) | 40 | 34 | 0.916 | **0.872** | 0.868 | 0.913 |

> YOLO metrics come from `results.csv` (ultralytics), RF-DETR metrics from `metrics.csv` (the trainer's own
> val evaluator). Absolute values across trackers are only approximately comparable;
> for the report, the relative before/after fine-tuning dynamics and behavior on real frames matter more.

**Conclusions**
- Fine-tuning provided the main improvement for both models; augmentations helped YOLO
  noticeably (mAP@50-95: 0.457 → 0.538), while for RF-DETR the difference is within noise (0.865 → 0.872).
- RF-DETR Medium produces higher and "more confident" detections: on the same frames,
  confidence is higher (0.974 vs 0.642 on `001.jpg`), with no misses across 16 frames,
  whereas YOLO missed `004.jpg` and produced duplicate boxes on `001/008/012`
  (see `results/yolo_detections.csv` vs `results/detr_detections.csv`).
- Cost: RF-DETR Medium is substantially heavier (≈130 MB of weights, 576 px input) versus
  ≈42 MB for YOLO26m at 640 px.

## Repository Structure

```
.
├── dataset/                     # dataset in YOLO format (train/valid/test + data.yaml)
├── instances_Train1.json        # manual COCO annotations (part 1)
├── instances_Train2.json        # manual COCO annotations (part 2)
├── results/
│   ├── grounding/coco_preannotation.json   # Grounding DINO pre-annotation
│   ├── yolo/001-016.jpg                    # YOLO predictions on test frames
│   ├── detr/001-016.jpg                    # RF-DETR predictions on the same frames
│   ├── yolo_detections.csv                 # YOLO detections (class, conf, bbox)
│   └── detr_detections.csv                 # RF-DETR detections (class, conf, bbox)
├── runs/
│   ├── detect/runs/finetune/yolo26m_ft_aug/    # curves, confusion matrix, batches, results.csv
│   ├── detect/runs/finetune/yolo26m_ft-3/      # same for the run without augmentations
│   └── finetune/rfdetr_medium_ft{,_aug}/       # metrics.csv, training_config.json, hparams.yaml
├── train_yolo.py / train_rfdetr.py # training
├── prepare_dataset.py             # COCO → YOLO + splits
├── verify_mapping.py              # annotation QA
├── evaluate_test.py               # test mAP (torchmetrics), before/after
├── batch_yolo.py / batch_detr.py / batch_grounding.py   # inference on batches of photos
├── heic2jpeg.py / rename_photos.py                      # photo preparation
└── README.md
```

Weights (`*.pt`, `*.pth`, `*.ckpt`), `.venv/`, `mlruns/`, and full-resolution source photos
are not included in the repository — see `.gitignore`.

## Reproduction

```bash
pip install -r requirements.txt

python prepare_dataset.py        # build data/det_dataset from json
python verify_mapping.py         # check the annotations
python train_yolo.py             # -> runs/finetune/yolo26m_ft_aug
python train_rfdetr.py           # -> runs/finetune/rfdetr_medium_ft_aug
python evaluate_test.py          # mAP on the test set
```

## Tools

Python 3.13, PyTorch 2.14 (CUDA 12.6), ultralytics 8.4, rfdetr, Grounding DINO,
torchmetrics, OpenCV, Pillow. Training — one RTX 4060 Laptop (8 GB).
