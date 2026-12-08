"""Prostate evaluation with connected-component processing."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import torch

RECIPE = Path(__file__).resolve().parent / 'recipes' / 'prostate'
sys.path.insert(0, str(RECIPE / 'dg_extensions'))
from datasets import load_prostate_case
from evaluate import _surface_metrics, predict_prostate_case
from models import networks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    device = torch.device('cuda')
    model = networks.UNet(in_channels=1, out_channels=2).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    domains, rows = {}, []
    for domain in ('BIDMC', 'BMC', 'HK', 'I2CVB', 'UCL'):
        files = sorted(p for p in (Path(args.data_path) / domain).glob('*.nii.gz')
                       if 'segmentation' not in p.name.lower())
        if not files:
            raise ValueError('No test volumes found for ' + domain)
        group = []
        for path in files:
            image, target, spacing = load_prostate_case(path)
            prediction = predict_prostate_case(model, image, 256, 16, device)
            if domain != 'UCL':
                labels, count = ndimage.label(prediction, ndimage.generate_binary_structure(3, 1))
                if count:
                    prediction = labels == (1 + int(np.argmax(np.bincount(labels.ravel())[1:])))
            metrics = _surface_metrics(prediction, target.astype(bool), spacing)
            group.append(metrics)
            rows.append(dict(domain=domain, case=path.name,
                             postprocessing='none' if domain == 'UCL' else '3d_lcc_6_connected', **metrics))
        domains[domain] = {k: float(np.mean([r[k] for r in group])) for k in group[0]}
        domains[domain]['cases'] = len(group)
        print(domain, domains[domain], flush=True)
    macro = {k: float(np.mean([d[k] for d in domains.values()])) for k in ('dice','iou','asd','hd95')}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(domains=domains, unseen_macro=macro, cases=rows), indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
