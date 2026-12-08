import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from medpy import metric
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF
from PIL import Image

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT / "fundus"))
sys.path.insert(0, str(HERE))

from datasets import PolypDataset, load_prostate_case, prostate_split
from models import networks


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["prostate", "polyp"], required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def overlap(prediction, target):
    intersection = np.logical_and(prediction, target).sum()
    denom = prediction.sum() + target.sum()
    dice = 2.0 * intersection / denom if denom else 1.0
    union = np.logical_or(prediction, target).sum()
    iou = intersection / union if union else 1.0
    return float(dice), float(iou)


def polyp_surface_metrics(prediction, target):
    dice, iou = overlap(prediction, target)
    if prediction.any() and target.any():
        asd = float(metric.binary.asd(prediction, target, voxelspacing=(1.0, 1.0)))
        hd95 = float(metric.binary.hd95(prediction, target, voxelspacing=(1.0, 1.0)))
    else:
        diagonal = float(np.sqrt(np.sum(np.asarray(prediction.shape, dtype=float) ** 2)))
        asd, hd95 = diagonal, diagonal
    return {"dice": dice, "iou": iou, "asd": asd, "hd95": hd95}


@torch.no_grad()
def evaluate_polyp(model, args, device):
    results = {}
    for domain in ("Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB"):
        dataset = PolypDataset(args.data_path, "test", args.image_size, domain)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        rows = []
        for images, labels, _ in loader:
            predictions = model(images.to(device))["out"].argmax(1).cpu().numpy()
            targets = labels.squeeze(1).numpy().astype(bool)
            rows.extend(polyp_surface_metrics(pred.astype(bool), target)
                        for pred, target in zip(predictions, targets))
        results[domain] = {key: float(np.mean([row[key] for row in rows]))
                           for key in ("dice", "iou", "asd", "hd95")}
        results[domain]["cases"] = len(rows)
    unseen = ("CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB")
    results["unseen_macro"] = {
        key: float(np.mean([results[d][key] for d in unseen]))
        for key in ("dice", "iou", "asd", "hd95")
    }
    return results


def _surface_metrics(prediction, target, spacing):
    dice, iou = overlap(prediction, target)
    if prediction.any() and target.any():
        return {"dice": dice, "iou": iou,
                "asd": float(metric.binary.asd(prediction, target, voxelspacing=spacing)),
                "hd95": float(metric.binary.hd95(prediction, target, voxelspacing=spacing))}
    diagonal = float(np.sqrt(np.sum((np.asarray(prediction.shape) * np.asarray(spacing)) ** 2)))
    return {"dice": dice, "iou": iou, "asd": diagonal, "hd95": diagonal}


@torch.no_grad()
def predict_prostate_case(model, image, image_size, batch_size, device):
    slices = []
    for section in image:
        pil = Image.fromarray(np.uint8(np.clip(section, 0, 1) * 255), mode="L")
        slices.append(TF.to_tensor(TF.resize(pil, [image_size, image_size], InterpolationMode.BILINEAR)))
    predictions = []
    for start in range(0, len(slices), batch_size):
        batch = torch.stack(slices[start:start + batch_size]).to(device)
        logits = model(batch)["out"]
        logits = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
        predictions.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(predictions).astype(bool)


@torch.no_grad()
def evaluate_prostate(model, args, device):
    root = Path(args.data_path)
    split = prostate_split(root, args.seed)
    domains = ["RUNMC_source_test", "BMC", "I2CVB", "UCL", "BIDMC", "HK"]
    results = {}
    for domain in domains:
        if domain == "RUNMC_source_test":
            image_paths = [root / "RUNMC" / name for name in split["source_test"]]
        else:
            image_paths = sorted(p for p in (root / domain).glob("*.nii.gz")
                                 if "segmentation" not in p.name.lower())
        rows = []
        for image_path in image_paths:
            image, target, spacing = load_prostate_case(image_path)
            prediction = predict_prostate_case(model, image, args.image_size, args.batch_size, device)
            row = {"case": image_path.name}
            row.update(_surface_metrics(prediction, target.astype(bool), spacing))
            rows.append(row)
        results[domain] = {key: float(np.mean([row[key] for row in rows]))
                           for key in ("dice", "iou", "asd", "hd95")}
        results[domain]["cases"] = len(rows)
    targets = ("BMC", "I2CVB", "UCL", "BIDMC", "HK")
    results["unseen_macro"] = {
        key: float(np.mean([results[d][key] for d in targets]))
        for key in ("dice", "iou", "asd", "hd95")
    }
    return results


def main():
    args = parse_args()
    device = torch.device("cuda")
    channels = 3 if args.task == "polyp" else 1
    model = networks.UNet(in_channels=channels, out_channels=2).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    results = evaluate_polyp(model, args, device) if args.task == "polyp" else evaluate_prostate(model, args, device)
    output = {"task": args.task, "checkpoint": str(Path(args.checkpoint).resolve()), "domains": results}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
