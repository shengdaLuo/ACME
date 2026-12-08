import argparse
import json
import os
import sys

from medpy import metric
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from exp_fundus.data.dataset import FundusDataset
from models import networks


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--checkpoint-a", required=True)
    parser.add_argument("--checkpoint-b")
    parser.add_argument("--weight-a", type=float, default=1.0)
    parser.add_argument("--fusion-space", choices=["probability", "logit"], default="logit")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    return parser.parse_args()


def binary_metrics(prediction, target):
    """Compute binary metrics with a singleton leading dimension."""
    prediction = prediction[np.newaxis, ...]
    target = target[np.newaxis, ...]
    if prediction.sum() == 0:
        return np.zeros(4, dtype=np.float64)
    return np.asarray(
        [
            metric.binary.dc(prediction, target),
            metric.binary.jc(prediction, target),
            metric.binary.hd95(prediction, target),
            metric.binary.asd(prediction, target),
        ],
        dtype=np.float64,
    )


def load_model(checkpoint, device):
    model = networks.UNet(in_channels=3, out_channels=3).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def evaluate_domain(models, data_path, domain, args, device):
    dataset = FundusDataset(
        image_path=data_path,
        stage="test",
        image_size=args.image_size,
        is_augmentation=False,
        modality=domain,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    rows = []
    class_rows = {"disc": [], "cup": []}
    for images, labels in loader:
        labels_np = labels.squeeze(1).long().numpy()
        outputs = []
        for model in models:
            logits = model(images.to(device))["out"]
            logits = F.interpolate(
                logits,
                size=labels_np.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            outputs.append(
                torch.softmax(logits, dim=1)
                if args.fusion_space == "probability"
                else logits
            )
        fused = outputs[0]
        if len(outputs) == 2:
            fused = args.weight_a * outputs[0] + (1.0 - args.weight_a) * outputs[1]
        predictions = fused.argmax(dim=1).cpu().numpy()
        for prediction, label in zip(predictions, labels_np):
            disc = binary_metrics(prediction == 1, label == 1)
            cup = binary_metrics(prediction == 2, label == 2)
            class_rows["disc"].append(disc)
            class_rows["cup"].append(cup)
            rows.append((disc + cup) / 2.0)

    names = ("dice", "jaccard", "hd95", "asd")
    values = np.stack(rows)
    return {
        "mean": {
            name: float(values[:, index].mean()) for index, name in enumerate(names)
        },
        "classwise": {
            class_name: {
                name: float(np.stack(metrics)[:, index].mean())
                for index, name in enumerate(names)
            }
            for class_name, metrics in class_rows.items()
        },
        "samples": len(rows),
    }


def main():
    args = parse_args()
    if args.checkpoint_b is None and args.weight_a != 1.0:
        raise ValueError("weight-a must be 1.0 for a single checkpoint")
    if not 0.0 <= args.weight_a <= 1.0:
        raise ValueError("weight-a must be in [0, 1]")
    device = torch.device("cuda")
    checkpoints = [args.checkpoint_a]
    if args.checkpoint_b:
        checkpoints.append(args.checkpoint_b)
    models = [load_model(checkpoint, device) for checkpoint in checkpoints]

    domains = ["BinRushed", "Drishti_GS", "Magrabia", "REFUGE"]
    domain_results = {}
    for domain in domains:
        domain_results[domain] = evaluate_domain(models, args.data_path, domain, args, device)
        print(domain, json.dumps(domain_results[domain]["mean"]), flush=True)
    average = {
        name: float(
            np.mean([domain_results[domain]["mean"][name] for domain in domains])
        )
        for name in ("dice", "jaccard", "hd95", "asd")
    }
    result = {
        "metric_protocol": (
            "Fundus: per-image class-1/class-2 mean; singleton batch axis "
            "for MedPy surface metrics; domain macro-average"
        ),
        "checkpoint_a": os.path.realpath(args.checkpoint_a),
        "checkpoint_b": os.path.realpath(args.checkpoint_b) if args.checkpoint_b else None,
        "weight_a": args.weight_a,
        "fusion_space": args.fusion_space,
        "domains": domain_results,
        "average": average,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(result, handle, indent=2)
    print("METRICS " + json.dumps(average), flush=True)


if __name__ == "__main__":
    main()
