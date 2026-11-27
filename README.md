# DEEP_DRIVE: Real-Time Perception & Semantic Segmentation for Autonomous Vehicles

Autonomous vehicle vision perception and road-scene parsing engine trained on the **Berkeley DeepDrive (BDD100k)** dataset.

---

## Architecture Overview

* **Backbone Encoder:** ResNet feature pyramid encoder capturing spatial scene semantics under diverse weather and lighting conditions.
* **Decoder Pipeline:** Multi-level UNet decoder with transposed convolution upsampling and lateral skip connections.
* **Perception Targets:** 8 critical drivable area and object classes including ego-lane, alternative lane, vehicles, pedestrians, and obstacles.

---

## Technical Features
* **SOLID Architecture:** Modularized decoupled components for data ingestion, loss formulations, training loops, and inference testers.
* **Configurable CLI:** Standard command-line interfaces for training hyperparameters and evaluation runs.
* **PyTorch Acceleration:** CUDA/MPS device auto-selection and pinned memory streaming.

---

## Quickstart

```bash
# Training
python src/train.py \
    --train-dir dataset/train \
    --valid-dir dataset/val \
    --batch-size 16 \
    --epochs 30 \
    --lr 0.001

# Inference
python src/test.py \
    --test-dir dataset/test \
    --weights weights/best_model.pth \
    --outputs-dir outputs/results/testing
```

---

## Tech Stack
* **Framework:** PyTorch, Torchvision, NumPy
* **Domain:** Computer Vision, Autonomous Driving Perception, Semantic Segmentation
