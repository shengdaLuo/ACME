import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from exp_fundus.data.dataset import FundusDataset
from models import networks
from wheels.loss_functions import DSCLossH
from wheels.model_init import init_weight
from wheels.torch_utils import seed_torch
from wheels.trajguard import (AppearanceTrajectoryGenerator,
                              BoundaryConditionedPrototypeMemory, DINOFeatureGuard,
                              TrajectorySearcher, prototype_consistency,
                              trajectory_consistency, update_direction_bank)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--dino-repo", required=True)
    parser.add_argument("--dino-weights", required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--backbone", default="UNet", choices=["UNet"])
    parser.add_argument("--train-modality", default="ORIGA")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--labeled-percentage", type=float, default=1.0)
    parser.add_argument("--num-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-directions", type=int, default=6)
    parser.add_argument("--alpha-grid", type=float, nargs="+", default=[0.35, 0.65, 1.0])
    parser.add_argument("--feature-threshold", type=float, default=0.18)
    parser.add_argument("--mask-threshold", type=float, default=0.15)
    parser.add_argument("--boundary-threshold", type=float, default=0.55)
    parser.add_argument("--lambda-hard", type=float, default=0.75)
    parser.add_argument("--lambda-consistency", type=float, default=0.08)
    parser.add_argument("--lambda-prototype", type=float, default=0.05)
    parser.add_argument("--lambda-boundary-prototype", type=float, default=0.0)
    parser.add_argument("--prototype-memory-momentum", type=float, default=0.95)
    parser.add_argument("--prototype-temperature", type=float, default=0.10)
    parser.add_argument("--prototype-boundary-weight", type=float, default=2.0)
    parser.add_argument("--prototype-feature-level", type=int, default=4,
                        choices=[0, 1, 2, 3, 4])
    parser.add_argument("--direction-lr", type=float, default=0.02)
    parser.add_argument("--direction-update-interval", type=int, default=8)
    parser.add_argument("--direction-orthogonality-weight", type=float, default=0.1)
    parser.add_argument("--orthogonalize-directions", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--qualification-mode", choices=["full", "none"], default="full")
    parser.add_argument("--rho", type=float, default=1.0)
    return parser.parse_args()


def forward_with_features(model, images, boundary_feature_level):
    features = model.net.backbone(images)
    logits = model.net.classifier(features)
    return logits, features[-1], features[boundary_feature_level]


@torch.no_grad()
def update_ema(teacher, student, decay):
    for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
        teacher_parameter.mul_(decay).add_(student_parameter, alpha=1.0 - decay)
    for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
        teacher_buffer.copy_(student_buffer)


def main():
    args = parse_args()
    seed_torch(args.seed)
    project_path = args.project + "_{}_label_{}_trainmodal_{}/".format(
        args.backbone, args.labeled_percentage, args.train_modality)
    weights_path = os.path.join(project_path, "weights")
    os.makedirs(weights_path, exist_ok=True)
    train_set = FundusDataset(image_path=args.data_path, stage="train",
                              image_size=args.image_size, is_augmentation=True,
                              labeled=True, percentage=args.labeled_percentage,
                              modality=args.train_modality, stycona=False)
    val_set = FundusDataset(image_path=args.data_path, stage="val",
                            image_size=args.image_size, is_augmentation=False,
                            modality=args.train_modality)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    device = torch.device("cuda")
    student = networks.UNet(in_channels=args.in_channels, out_channels=args.num_classes).to(device)
    init_weight(student.net.classifier, nn.init.kaiming_normal_, nn.BatchNorm2d,
                1e-5, 0.1, mode="fan_in", nonlinearity="relu")
    teacher = copy.deepcopy(student).to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    generator = AppearanceTrajectoryGenerator(args.num_directions).to(device)
    if args.orthogonalize_directions:
        generator.project_directions(orthogonalize=True)
    feature_guard = DINOFeatureGuard(args.dino_repo, args.dino_weights).to(device).eval()
    searcher = TrajectorySearcher(generator, feature_guard, args.alpha_grid,
                                  args.feature_threshold, args.mask_threshold,
                                  args.boundary_threshold,
                                  qualification_mode=args.qualification_mode)
    criterion = DSCLossH(num_classes=args.num_classes, device=device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.999))
    direction_optimizer = torch.optim.Adam([generator.directions], lr=args.direction_lr)
    boundary_prototypes = BoundaryConditionedPrototypeMemory(
        args.num_classes, feature_dim=[16, 32, 64, 128, 256][args.prototype_feature_level],
        momentum=args.prototype_memory_momentum,
        temperature=args.prototype_temperature,
        boundary_weight=args.prototype_boundary_weight).to(device)

    best_loss = float("inf")
    best_epoch = 0
    history = []
    global_step = 0
    for epoch in range(1, args.num_epochs + 1):
        student.train()
        epoch_losses, search_stats, direction_difficulties = [], [], []
        component_losses = {name: [] for name in (
            "source", "hard", "trajectory", "prototype", "boundary_prototype")}
        for _, labels, augmented, _ in train_loader:
            images = augmented.to(device)
            labels = labels.squeeze(1).long().to(device)
            global_step += 1
            if epoch > args.warmup_epochs and global_step % args.direction_update_interval == 0:
                direction_difficulties.append(update_direction_bank(
                    student, generator, direction_optimizer, images, labels,
                    alpha=max(args.alpha_grid),
                    orthogonality_weight=args.direction_orthogonality_weight,
                    orthogonalize=args.orthogonalize_directions))

            source_logits, source_features, source_boundary_features = forward_with_features(
                student, images, args.prototype_feature_level)
            source_loss = criterion(source_logits, labels)
            if epoch <= args.warmup_epochs:
                loss = source_loss
            else:
                hard_images, stats = searcher.search(student, teacher, images, labels)
                search_stats.append(stats)
                hard_logits, hard_features, hard_boundary_features = forward_with_features(
                    student, hard_images, args.prototype_feature_level)
                hard_loss = criterion(hard_logits, labels)
                consistency = trajectory_consistency(source_logits, hard_logits)
                prototypes = prototype_consistency(source_features, hard_features, labels,
                                                   args.num_classes)
                boundary_prototypes.update(source_boundary_features, labels)
                boundary_prototype_loss = boundary_prototypes(hard_boundary_features, labels)
                component_losses["source"].append(float(source_loss.detach().cpu()))
                component_losses["hard"].append(float(hard_loss.detach().cpu()))
                component_losses["trajectory"].append(float(consistency.detach().cpu()))
                component_losses["prototype"].append(float(prototypes.detach().cpu()))
                component_losses["boundary_prototype"].append(
                    float(boundary_prototype_loss.detach().cpu()))
                loss = (source_loss + args.lambda_hard * hard_loss +
                        args.lambda_consistency * consistency +
                        args.lambda_prototype * prototypes +
                        args.lambda_boundary_prototype * boundary_prototype_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema(teacher, student, args.ema_decay)
            epoch_losses.append(float(loss.detach().cpu()))

        student.eval()
        validation_losses = []
        with torch.no_grad():
            for images, labels in val_loader:
                logits = student(images.to(device))["out"]
                validation_losses.append(float(criterion(
                    logits, labels.squeeze(1).long().to(device)).cpu()))
        validation_loss = float(np.mean(validation_losses))
        aggregated = {}
        if search_stats:
            for key in search_stats[0]:
                aggregated[key] = float(np.mean([row[key] for row in search_stats]))
        row = {"epoch": epoch, "rho": args.rho, "qualification_mode": args.qualification_mode,
               "alpha_grid": list(args.alpha_grid), "train_loss": float(np.mean(epoch_losses)),
               "validation_loss": validation_loss, "search": aggregated,
               "loss_components": {
                   key: float(np.mean(values)) if values else None
                   for key, values in component_losses.items()},
               "direction_difficulty": float(np.mean(direction_difficulties)) if direction_difficulties else None}
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation_loss <= best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            torch.save(student.state_dict(), os.path.join(weights_path, "best.pth"))
        torch.save(student.state_dict(), os.path.join(weights_path, "last.pth"))
        torch.save(generator.state_dict(), os.path.join(weights_path, "trajectory_generator.pth"))
        torch.save(boundary_prototypes.state_dict(),
                   os.path.join(weights_path, "boundary_prototype_memory.pth"))
        with open(os.path.join(project_path, "history.json"), "w") as handle:
            json.dump(history, handle, indent=2)

    summary = {"best_epoch": best_epoch, "best_source_validation_loss": best_loss,
               "directions": generator.normalized_directions().detach().cpu().tolist()}
    with open(os.path.join(project_path, "training_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print("TRAINING_FINISHED " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
