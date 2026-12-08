import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT / "fundus"))
sys.path.insert(0, str(HERE))

from datasets import build_datasets
from models import networks
from wheels.loss_functions import DSCLossH
from wheels.model_init import init_weight
from wheels.torch_utils import seed_torch
from wheels.trajguard import (AppearanceTrajectoryGenerator, DINOFeatureGuard,
                              TrajectorySearcher, trajectory_consistency,
                              update_direction_bank)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["prostate", "polyp"], required=True)
    parser.add_argument("--method", choices=["trajguard", "source_only"], required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--dino-repo", required=True)
    parser.add_argument("--dino-weights", required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-directions", type=int, default=5)
    parser.add_argument("--alpha-grid", type=float, nargs="+", default=[0.35, 0.65, 1.0])
    parser.add_argument("--feature-threshold", type=float, default=0.18)
    parser.add_argument("--mask-threshold", type=float, default=0.15)
    parser.add_argument("--boundary-threshold", type=float, default=0.55)
    parser.add_argument("--lambda-hard", type=float, default=0.75)
    parser.add_argument("--lambda-consistency", type=float, default=0.10)
    parser.add_argument("--direction-lr", type=float, default=0.02)
    parser.add_argument("--direction-update-interval", type=int, default=8)
    parser.add_argument("--direction-orthogonality-weight", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--orthogonalize-directions", action="store_true")
    return parser.parse_args()


def forward_with_features(model, images):
    features = model.net.backbone(images)
    return model.net.classifier(features), features[-1]


@torch.no_grad()
def update_ema(teacher, student, decay):
    for target, source in zip(teacher.parameters(), student.parameters()):
        target.mul_(decay).add_(source, alpha=1.0 - decay)
    for target, source in zip(teacher.buffers(), student.buffers()):
        target.copy_(source)


def main():
    args = parse_args()
    seed_torch(args.seed)
    output = Path(args.project)
    weights = output / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    channels = 3 if args.task == "polyp" else 1
    train_set, val_set = build_datasets(args.task, args.data_path, args.image_size, args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    device = torch.device("cuda")
    student = networks.UNet(in_channels=channels, out_channels=2).to(device)
    init_weight(student.net.classifier, nn.init.kaiming_normal_, nn.BatchNorm2d,
                1e-5, 0.1, mode="fan_in", nonlinearity="relu")
    criterion = DSCLossH(num_classes=2, device=device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))

    teacher = generator = searcher = direction_optimizer = None
    if args.method == "trajguard":
        teacher = copy.deepcopy(student).to(device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        generator = AppearanceTrajectoryGenerator(args.num_directions).to(device)
        generator.project_directions(orthogonalize=args.orthogonalize_directions)
        feature_guard = DINOFeatureGuard(args.dino_repo, args.dino_weights).to(device).eval()
        searcher = TrajectorySearcher(generator, feature_guard, args.alpha_grid,
                                      args.feature_threshold, args.mask_threshold,
                                      args.boundary_threshold)
        direction_optimizer = torch.optim.Adam([generator.directions], lr=args.direction_lr)

    best_loss = float("inf")
    best_epoch = 0
    history = []
    global_step = 0
    for epoch in range(1, args.num_epochs + 1):
        student.train()
        epoch_losses, search_stats, direction_difficulties = [], [], []
        for _, labels, augmented, _ in train_loader:
            images = augmented.to(device)
            labels = labels.squeeze(1).long().to(device)
            global_step += 1
            if (args.method == "trajguard" and epoch > args.warmup_epochs and
                    global_step % args.direction_update_interval == 0):
                direction_difficulties.append(update_direction_bank(
                    student, generator, direction_optimizer, images, labels,
                    alpha=max(args.alpha_grid),
                    orthogonality_weight=args.direction_orthogonality_weight,
                    orthogonalize=args.orthogonalize_directions))
            source_logits, _ = forward_with_features(student, images)
            source_loss = criterion(source_logits, labels)
            if args.method == "source_only" or epoch <= args.warmup_epochs:
                loss = source_loss
            else:
                hard_images, stats = searcher.search(student, teacher, images, labels)
                search_stats.append(stats)
                hard_logits, _ = forward_with_features(student, hard_images)
                loss = (source_loss + args.lambda_hard * criterion(hard_logits, labels) +
                        args.lambda_consistency * trajectory_consistency(source_logits, hard_logits))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if teacher is not None:
                update_ema(teacher, student, args.ema_decay)
            epoch_losses.append(float(loss.detach().cpu()))

        student.eval()
        validation_losses = []
        with torch.no_grad():
            for images, labels, _ in val_loader:
                logits = student(images.to(device))["out"]
                validation_losses.append(float(criterion(logits, labels.squeeze(1).long().to(device)).cpu()))
        validation_loss = float(np.mean(validation_losses))
        aggregated = {}
        if search_stats:
            for key in search_stats[0]:
                aggregated[key] = float(np.mean([row[key] for row in search_stats]))
        row = {
            "epoch": epoch, "train_loss": float(np.mean(epoch_losses)),
            "validation_loss": validation_loss, "search": aggregated,
            "direction_difficulty": (float(np.mean(direction_difficulties))
                                     if direction_difficulties else None),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation_loss <= best_loss:
            best_loss, best_epoch = validation_loss, epoch
            torch.save(student.state_dict(), weights / "best.pth")
        torch.save(student.state_dict(), weights / "last.pth")
        if generator is not None:
            torch.save(generator.state_dict(), weights / "trajectory_generator.pth")
        (output / "history.json").write_text(json.dumps(history, indent=2))

    summary = {"best_epoch": best_epoch, "best_source_validation_loss": best_loss}
    if generator is not None:
        summary["directions"] = generator.normalized_directions().detach().cpu().tolist()
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("TRAINING_FINISHED " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
