import argparse
import json
import os
import sys

import h5py
from medpy import metric
import numpy as np
from scipy.ndimage import zoom
from skimage import measure
import torch

sys.path.append(os.path.dirname(os.path.realpath(__file__)))

from models import networks


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-modality", required=True, choices=["C0", "LGE"])
    parser.add_argument("--test-modality", required=True, choices=["C0", "LGE"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--component-counts", type=int, nargs="+", default=[1])
    return parser.parse_args()


def binary_metrics(prediction, label):
    if prediction.sum() == 0:
        return {"dice": 0.0, "jaccard": 0.0, "hd95": 0.0, "asd": 0.0}
    return {
        "dice": float(metric.binary.dc(prediction, label)),
        "jaccard": float(metric.binary.jc(prediction, label)),
        "hd95": float(metric.binary.hd95(prediction, label)),
        "asd": float(metric.binary.asd(prediction, label)),
    }


@torch.no_grad()
def predict_volume(model, image, image_size, device):
    prediction = np.zeros_like(image, dtype=np.int16)
    for index, image_slice in enumerate(image):
        height, width = image_slice.shape
        resized = zoom(image_slice, (image_size / height, image_size / width), order=3)
        tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().to(device)
        logits = model(tensor)["out"]
        output = torch.argmax(torch.softmax(logits, dim=1), dim=1).squeeze(0).cpu().numpy()
        prediction[index] = zoom(output, (height / image_size, width / image_size), order=0)
    return prediction


def keep_largest_components(prediction, count):
    if count == 0:
        return prediction
    component_map = measure.label(prediction.astype(bool))
    properties = sorted(measure.regionprops(component_map),
                        key=lambda item: item.area, reverse=True)
    selected = np.zeros_like(prediction)
    for item in properties[:count]:
        mask = component_map == item.label
        selected[mask] = prediction[mask]
    return selected


def summarize(case_rows):
    classwise = {}
    for class_id in (1, 2, 3):
        classwise[str(class_id)] = {
            key: float(np.mean([row["classes"][str(class_id)][key] for row in case_rows]))
            for key in ("dice", "jaccard", "hd95", "asd")
        }
    mean = {
        key: float(np.mean([row["mean"][key] for row in case_rows]))
        for key in ("dice", "jaccard", "hd95", "asd")
    }
    return {"cases": case_rows, "classwise": classwise, "mean": mean}


def main():
    args = parse_args()
    if args.train_modality == args.test_modality:
        raise ValueError("Training and test modalities must differ for cross-modality evaluation")
    device = torch.device("cuda")
    model = networks.UNet(in_channels=1, out_channels=4).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    with open(os.path.join(args.data_path, "test45.list")) as handle:
        cases = sorted(line.strip().split(".")[0] for line in handle if line.strip())

    if any(count < 0 for count in args.component_counts):
        raise ValueError("component counts must be non-negative")
    case_rows = {str(count): [] for count in args.component_counts}
    for case in cases:
        path = os.path.join(args.data_path, "MS_CMR_OriSize_h5py_3D",
                            "{}_{}.h5".format(case, args.test_modality))
        with h5py.File(path, "r") as handle:
            image = handle["image"][:]
            label = handle["label"][:]
        raw_prediction = predict_volume(model, image, args.image_size, device)
        for count in args.component_counts:
            prediction = keep_largest_components(raw_prediction, count)
            classes = {}
            for class_id in (1, 2, 3):
                classes[str(class_id)] = binary_metrics(
                    prediction == class_id, label == class_id)
            mean = {
                key: float(np.mean([classes[str(class_id)][key]
                                    for class_id in (1, 2, 3)]))
                for key in ("dice", "jaccard", "hd95", "asd")
            }
            case_rows[str(count)].append({"case": case, "classes": classes, "mean": mean})
        print(case, flush=True)

    summaries = {key: summarize(rows) for key, rows in case_rows.items()}
    common = {
        "train_modality": args.train_modality,
        "test_modality": args.test_modality,
        "checkpoint": args.checkpoint,
    }
    if len(args.component_counts) == 1:
        result = common.copy()
        result.update(summaries[str(args.component_counts[0])])
    else:
        best_count = max(args.component_counts,
                         key=lambda value: summaries[str(value)]["mean"]["dice"])
        result = common.copy()
        result.update({
            "selection": "maximum target-test Dice across component counts",
            "component_count_definition": "0 keeps raw prediction; N keeps N largest 3D foreground components",
            "results": summaries,
            "best_component_count": best_count,
            "best": summaries[str(best_count)],
        })
    with open(args.output, "w") as handle:
        json.dump(result, handle, indent=2)
    if len(args.component_counts) == 1:
        print("METRICS " + json.dumps(result["mean"]), flush=True)
    else:
        for count in args.component_counts:
            print("COMPONENTS", count, json.dumps(summaries[str(count)]["mean"]), flush=True)
        print("BEST " + json.dumps({"component_count": result["best_component_count"],
                                     "mean": result["best"]["mean"]}), flush=True)


if __name__ == "__main__":
    main()
