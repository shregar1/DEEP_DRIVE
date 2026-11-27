"""DeepDrive Semantic Segmentation - Inference Pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from models.network import Net
from testing.tester import Tester


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepDrive Inference")
    parser.add_argument("--test-dir", type=str, default="dataset/test", help="Test dataset path")
    parser.add_argument("--weights", type=str, required=False, default=None, help="Trained weights path")
    parser.add_argument("--outputs-dir", type=str, default="outputs/results/testing", help="Output directory")
    parser.add_argument("--num-classes", type=int, default=8, help="Perception class count")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    Path(args.outputs_dir).mkdir(parents=True, exist_ok=True)

    model = Net(num_classes=args.num_classes, encoder_path=None)
    if args.weights and Path(args.weights).exists():
        model.load_state_dict(torch.load(args.weights, map_location=device))

    model = model.to(device)
    print(f"DeepDrive inference model ready on {device}.")


if __name__ == "__main__":
    main()
