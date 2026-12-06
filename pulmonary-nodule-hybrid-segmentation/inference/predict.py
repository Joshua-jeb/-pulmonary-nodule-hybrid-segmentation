"""Run pulmonary nodule segmentation with the corrected hybrid model.

Input preprocessing follows the LIDC training Dataset implementation:
- read a 2D CT slice as grayscale
- resize to 320 x 320 with OpenCV INTER_LINEAR
- convert to float32 and divide by 255
- replicate grayscale into three channels

The model returns logits. Sigmoid probabilities are thresholded at 0.5.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this file directly from the repository without installation.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch

from models import CorrectedHybrid


def load_model(checkpoint_path: Path, device: torch.device) -> CorrectedHybrid:
    model = CorrectedHybrid()
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: Path, image_size: int = 320) -> tuple[np.ndarray, torch.Tensor]:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read input image: {image_path}")

    resized = cv2.resize(
        image, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    )
    normalized = resized.astype(np.float32) / 255.0
    three_channel = np.stack([normalized, normalized, normalized], axis=0)
    tensor = torch.from_numpy(np.ascontiguousarray(three_channel)).float().unsqueeze(0)
    return resized, tensor


def predict(
    model: CorrectedHybrid,
    image_tensor: torch.Tensor,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        logits = model(image_tensor.to(device))
        probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

    binary_mask = (probabilities >= threshold).astype(np.uint8) * 255
    probability_map = np.clip(probabilities * 255.0, 0, 255).astype(np.uint8)
    return probability_map, binary_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Pulmonary nodule segmentation inference")
    parser.add_argument("--image", required=True, type=Path, help="Path to a 2D CT slice image")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to best_model.pth")
    parser.add_argument("--output-dir", default=Path("outputs"), type=Path)
    parser.add_argument("--threshold", default=0.5, type=float)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Input image does not exist: {args.image}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(args.checkpoint, device)
    resized_image, image_tensor = preprocess_image(args.image)
    probability_map, binary_mask = predict(
        model, image_tensor, device, args.threshold
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    resized_path = args.output_dir / f"{stem}_input_320.png"
    probability_path = args.output_dir / f"{stem}_probability.png"
    mask_path = args.output_dir / f"{stem}_mask.png"

    cv2.imwrite(str(resized_path), resized_image)
    cv2.imwrite(str(probability_path), probability_map)
    cv2.imwrite(str(mask_path), binary_mask)

    print("Inference completed.")
    print(f"Resized input: {resized_path}")
    print(f"Probability map: {probability_path}")
    print(f"Binary mask (threshold={args.threshold:.2f}): {mask_path}")
    print("Note: This is a segmentation output, not a cancer diagnosis.")


if __name__ == "__main__":
    main()
