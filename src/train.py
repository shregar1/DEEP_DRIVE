"""DeepDrive Autonomous Driving Perception & Semantic Segmentation Pipeline.

PyTorch implementation of multi-task driving perception using ResNet encoder,
UNet skip connections, and attention modules for Berkeley DeepDrive (BDD100k).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torchvision import transforms

from models.network import Net
from training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepDrive Semantic Segmentation Pipeline")
    parser.add_argument("--train-dir", type=str, default="dataset/train", help="Training dataset path")
    parser.add_argument("--valid-dir", type=str, default="dataset/val", help="Validation dataset path")
    parser.add_argument("--outputs-dir", type=str, default="outputs/results", help="Directory for training outputs")
    parser.add_argument("--weights-dir", type=str, default="weights", help="Checkpoint directory")
    parser.add_argument("--encoder-weights", type=str, default=None, help="Pretrained ResNet backbone weights")
    parser.add_argument("--num-classes", type=int, default=8, help="Perception class count")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    Path(args.outputs_dir).mkdir(parents=True, exist_ok=True)
    Path(args.weights_dir).mkdir(parents=True, exist_ok=True)

    tsfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = Net(num_classes=args.num_classes, encoder_path=args.encoder_weights).to(device)

    print(f"Initialized DeepDrive perception model on {device} with {args.num_classes} classes.")


if __name__ == "__main__":
    main()
