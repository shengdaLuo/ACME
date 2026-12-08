import os
import sys

import torch
from torch import nn
import torch.nn.functional as F


def segmentation_loss_per_sample(logits, labels):
    ce = F.cross_entropy(logits, labels, reduction="none").mean(dim=(1, 2))
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(labels, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    intersection = (probs * one_hot).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + one_hot.sum(dim=(2, 3))
    dice_loss = (1.0 - (2.0 * intersection + 1e-5) / (union + 1e-5)).mean(dim=1)
    return dice_loss + 0.25 * ce


class AppearanceTrajectoryGenerator(nn.Module):
    """Bounded appearance renderer for RGB and grayscale acquisition changes."""

    def __init__(self, num_directions=6):
        super().__init__()
        latent_dim = 10
        initial = torch.zeros(num_directions, latent_dim)
        seeds = [
            [0.8, 0.4, 0.2, 0.6, -0.2, -0.3, 0.2, 0.3, 0.0, 0.1],
            [-0.5, 0.8, -0.4, -0.2, 0.5, 0.3, 0.5, -0.2, 0.3, -0.2],
            [0.2, -0.4, 0.7, 0.5, -0.3, 0.4, -0.6, 0.2, -0.3, 0.4],
            [-0.3, 0.2, -0.5, -0.5, 0.2, 0.7, 0.4, 0.5, 0.2, 0.6],
            [0.4, -0.6, 0.3, 0.2, 0.6, -0.4, -0.2, -0.5, 0.5, -0.5],
            [-0.2, 0.5, 0.5, -0.3, -0.4, 0.6, 0.7, 0.1, -0.5, 0.3],
        ]
        for index in range(num_directions):
            initial[index] = torch.tensor(seeds[index % len(seeds)])
        self.directions = nn.Parameter(F.normalize(initial, dim=1))
        self.register_buffer("scales", torch.tensor(
            [0.22, 0.55, 0.65, 0.35, 0.35, 0.35, 0.55, 0.30, 0.30, 0.65]
        ))

    def normalized_directions(self):
        return F.normalize(self.directions, dim=1)

    def project_directions(self, orthogonalize=False):
        with torch.no_grad():
            if orthogonalize:
                if self.directions.shape[0] > self.directions.shape[1]:
                    raise ValueError("cannot orthogonalize more directions than latent dimensions")
                basis, _ = torch.linalg.qr(self.directions.t(), mode="reduced")
                self.directions.copy_(basis.t())
            else:
                self.directions.copy_(self.normalized_directions())

    def forward(self, images, latent):
        params = torch.tanh(latent) * self.scales.view(1, -1)
        brightness, contrast, gamma = params[:, 0], params[:, 1], params[:, 2]
        channel_gain = params[:, 3:6]
        saturation, illum_x, illum_radial, blur = [params[:, i] for i in range(6, 10)]

        output = images
        channel_mean = output.mean(dim=(2, 3), keepdim=True)
        output = (output - channel_mean) * (1.0 + contrast[:, None, None, None]) + channel_mean
        output = output + brightness[:, None, None, None]
        output = output.clamp(1e-4, 1.0).pow(torch.exp(gamma)[:, None, None, None])
        grayscale = output.shape[1] == 1
        if grayscale:
            gain = channel_gain[:, 0:1]
            bias_y = channel_gain[:, 1]
            texture_strength = channel_gain[:, 2]
            channel_gain = gain
        else:
            channel_gain = channel_gain[:, :output.shape[1]]
        output = output * torch.exp(channel_gain)[:, :, None, None]
        gray = output.mean(dim=1, keepdim=True)
        if not grayscale:
            output = gray + (output - gray) * (1.0 + saturation[:, None, None, None])

        height, width = output.shape[-2:]
        ys = torch.linspace(-1.0, 1.0, height, device=output.device, dtype=output.dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=output.device, dtype=output.dtype)
        yy, xx = torch.meshgrid(ys, xs)
        radial = 1.0 - (xx.square() + yy.square()).clamp_max(1.0)
        illumination = (illum_x[:, None, None] * xx[None] +
                        illum_radial[:, None, None] * radial[None])
        if grayscale:
            illumination = (illumination + bias_y[:, None, None] * yy[None] +
                            saturation[:, None, None] * (xx * yy)[None])
        output = output * (1.0 + illumination[:, None])

        if grayscale:
            texture = torch.sin(3.0 * torch.pi * xx) * torch.sin(3.0 * torch.pi * yy)
            output = output + 0.08 * texture_strength[:, None, None, None] * texture[None, None]

        blurred = F.avg_pool2d(output, kernel_size=5, stride=1, padding=2)
        output = output + blur[:, None, None, None] * (blurred - output)
        return output.clamp(0.0, 1.0)

    def candidate_latents(self, alphas):
        directions = self.normalized_directions()
        alpha_tensor = directions.new_tensor(alphas)
        return (directions[:, None, :] * alpha_tensor[None, :, None]).reshape(-1, directions.shape[1])

    def orthogonality_loss(self):
        directions = self.normalized_directions()
        gram = directions @ directions.t()
        identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        return (gram - identity).square().mean()


class DINOFeatureGuard(nn.Module):
    def __init__(self, repo_path, weight_path):
        super().__init__()
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        import vision_transformer as vits
        self.model = vits.vit_small(patch_size=8, num_classes=0)
        state = torch.load(weight_path, map_location="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def spatial_features(self, images, chunk_size=16):
        outputs = []
        for chunk in images.split(chunk_size):
            if chunk.shape[1] == 1:
                chunk = chunk.repeat(1, 3, 1, 1)
            resized = F.interpolate(chunk, size=(224, 224), mode="bilinear", align_corners=False)
            normalized = (resized - self.mean) / self.std
            tokens = self.model.get_intermediate_layers(normalized, n=1)[0][:, 1:, :]
            outputs.append(F.normalize(tokens, dim=-1))
        return torch.cat(outputs, dim=0)

    @staticmethod
    def correspondence_distance(source_features, candidate_features):
        return 1.0 - (source_features * candidate_features).sum(dim=-1).mean(dim=-1)

    @torch.no_grad()
    def streamed_correspondence_distance(self, source_features, candidates,
                                         batch_size, chunk_size=8):
        distances = []
        offset = 0
        for chunk in candidates.split(chunk_size):
            candidate_features = self.spatial_features(chunk, chunk_size=chunk_size)
            source_indices = torch.arange(offset, offset + len(chunk), device=chunk.device) % batch_size
            distances.append(self.correspondence_distance(
                source_features[source_indices], candidate_features))
            offset += len(chunk)
        return torch.cat(distances)


def image_gradient(images):
    gray = images.mean(dim=1, keepdim=True)
    sobel_x = gray.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(2, 3)
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    return torch.sqrt(gx.square() + gy.square() + 1e-8)


def label_boundary_mask(labels):
    masks = []
    for class_id in range(1, int(labels.max().item()) + 1):
        mask = (labels == class_id).float().unsqueeze(1)
        dilation = F.max_pool2d(mask, 3, stride=1, padding=1)
        erosion = -F.max_pool2d(-mask, 3, stride=1, padding=1)
        masks.append((dilation - erosion).clamp(0.0, 1.0))
    if not masks:
        return labels.new_zeros((labels.shape[0], 1, *labels.shape[-2:]), dtype=torch.float32)
    boundary = masks[0]
    for mask in masks[1:]:
        boundary = torch.maximum(boundary, mask)
    return boundary


def boundary_visibility_distance(source, candidate, labels):
    boundary = label_boundary_mask(labels)
    source_strength = (image_gradient(source) * boundary).sum((1, 2, 3)) / (boundary.sum((1, 2, 3)) + 1e-6)
    candidate_strength = (image_gradient(candidate) * boundary).sum((1, 2, 3)) / (boundary.sum((1, 2, 3)) + 1e-6)
    return torch.abs(torch.log((candidate_strength + 1e-4) / (source_strength + 1e-4)))


def soft_mask_distance(source_logits, candidate_logits):
    source = torch.softmax(source_logits, dim=1)
    candidate = torch.softmax(candidate_logits, dim=1)
    # Mean absolute difference between the two class-probability maps.
    return torch.abs(source - candidate).mean(dim=(1, 2, 3))


def prototype_consistency(source_features, candidate_features, labels, num_classes=3):
    resized_labels = F.interpolate(labels[:, None].float(), size=source_features.shape[-2:],
                                   mode="nearest").squeeze(1).long()
    losses = []
    for class_id in range(num_classes):
        mask = (resized_labels == class_id).float().unsqueeze(1)
        denominator = mask.sum(dim=(0, 2, 3)).clamp_min(1.0)
        source_prototype = (source_features * mask).sum(dim=(0, 2, 3)) / denominator
        candidate_prototype = (candidate_features * mask).sum(dim=(0, 2, 3)) / denominator
        losses.append(1.0 - F.cosine_similarity(source_prototype[None], candidate_prototype[None]).mean())
    return torch.stack(losses).mean()


class BoundaryConditionedPrototypeMemory(nn.Module):
    """Training-only EMA anchors for class interiors and anatomical boundaries."""

    def __init__(self, num_classes, feature_dim=256, momentum=0.95,
                 temperature=0.10, boundary_weight=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.temperature = temperature
        self.boundary_weight = boundary_weight
        self.register_buffer("prototypes", torch.zeros(num_classes, 2, feature_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, 2, dtype=torch.bool))

    @staticmethod
    def _region_targets(labels, spatial_size, num_classes):
        resized = F.interpolate(labels[:, None].float(), size=spatial_size,
                                mode="nearest").squeeze(1).long()
        if resized.min() < 0 or resized.max() >= num_classes:
            raise ValueError("labels outside prototype memory class range")
        boundary = label_boundary_mask(resized).squeeze(1) > 0.0
        return resized * 2 + boundary.long()

    @torch.no_grad()
    def update(self, source_features, labels):
        targets = self._region_targets(
            labels, source_features.shape[-2:], self.num_classes)
        normalized = F.normalize(source_features.detach(), dim=1)
        for group_id in range(self.num_classes * 2):
            mask = targets == group_id
            if not mask.any():
                continue
            prototype = normalized.permute(0, 2, 3, 1)[mask].mean(dim=0)
            prototype = F.normalize(prototype, dim=0)
            class_id, region_id = divmod(group_id, 2)
            if self.initialized[class_id, region_id]:
                prototype = (self.momentum * self.prototypes[class_id, region_id] +
                             (1.0 - self.momentum) * prototype)
                prototype = F.normalize(prototype, dim=0)
            self.prototypes[class_id, region_id].copy_(prototype)
            self.initialized[class_id, region_id] = True

    def forward(self, candidate_features, labels):
        targets = self._region_targets(
            labels, candidate_features.shape[-2:], self.num_classes)
        features = F.normalize(candidate_features, dim=1).permute(0, 2, 3, 1)
        anchors = F.normalize(self.prototypes.reshape(-1, self.prototypes.shape[-1]), dim=1)
        valid_anchors = self.initialized.reshape(-1)
        logits = torch.matmul(features, anchors.t()) / self.temperature
        logits = logits.masked_fill(~valid_anchors.view(1, 1, 1, -1), -1e4)
        per_pixel = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
        ).view_as(targets)

        group_losses, group_weights = [], []
        for group_id in range(self.num_classes * 2):
            mask = targets == group_id
            if not mask.any():
                continue
            region_weight = self.boundary_weight if group_id % 2 else 1.0
            group_losses.append(per_pixel[mask].mean() * region_weight)
            group_weights.append(region_weight)
        if not group_losses:
            return candidate_features.sum() * 0.0
        return torch.stack(group_losses).sum() / sum(group_weights)


def trajectory_consistency(source_logits, candidate_logits):
    source_prob = torch.softmax(source_logits, dim=1)
    candidate_log_prob = torch.log_softmax(candidate_logits, dim=1)
    pixels = source_logits.shape[-1] * source_logits.shape[-2]
    return F.kl_div(candidate_log_prob, source_prob.detach(), reduction="batchmean") / pixels


def trajectory_path_consistency(source_logits, path_logits, valid_mask=None):
    """Prediction consistency over every verified point on a selected path."""
    if path_logits.ndim != 5:
        raise ValueError("path logits must be [A,B,C,H,W]")
    source_prob = torch.softmax(source_logits, dim=1).detach().unsqueeze(0)
    path_log_prob = torch.log_softmax(path_logits, dim=2)
    per_pixel = F.kl_div(
        path_log_prob, source_prob.expand_as(path_log_prob), reduction="none")
    per_sample = per_pixel.sum(dim=2).mean(dim=(2, 3))
    if valid_mask is None:
        return per_sample.mean()
    weights = valid_mask.to(per_sample.dtype)
    return (per_sample * weights).sum() / weights.sum().clamp_min(1.0)


def refined_alpha_grid(alphas, refinement_steps=0):
    values = sorted(set(float(alpha) for alpha in alphas if alpha > 0.0))
    if not values:
        raise ValueError("alpha grid must contain a positive value")
    for _ in range(int(refinement_steps)):
        boundaries = [0.0] + values
        midpoints = [0.5 * (left + right)
                     for left, right in zip(boundaries[:-1], boundaries[1:])]
        values = sorted(set(values + midpoints))
    return values


class TrajectorySearcher:
    def __init__(self, generator, feature_guard, alphas, feature_threshold,
                 mask_threshold, boundary_threshold, candidate_chunk=32,
                 dino_topk=2, alpha_refinement_steps=0,
                 topology_guard=None, prompt_guard=None,
                 exact_feature_search=False, qualification_mode="full"):
        self.generator = generator
        self.feature_guard = feature_guard
        self.alphas = refined_alpha_grid(alphas, alpha_refinement_steps)
        self.feature_threshold = feature_threshold
        self.mask_threshold = mask_threshold
        self.boundary_threshold = boundary_threshold
        self.candidate_chunk = candidate_chunk
        self.dino_topk = dino_topk
        self.topology_guard = topology_guard
        self.prompt_guard = prompt_guard
        self.exact_feature_search = exact_feature_search
        if qualification_mode not in ("full", "none"):
            raise ValueError("qualification_mode must be full or none")
        self.qualification_mode = qualification_mode

    @torch.no_grad()
    def search(self, student, teacher, source, labels, return_details=False):
        batch_size = source.shape[0]
        latents = self.generator.candidate_latents(self.alphas)
        count = latents.shape[0]
        repeated_source = source.repeat(count, 1, 1, 1)
        if hasattr(self.generator, "generate_candidates"):
            candidates = self.generator.generate_candidates(source, self.alphas)
        else:
            expanded_latents = latents[:, None, :].expand(
                count, batch_size, *latents.shape[1:]).reshape(
                    count * batch_size, *latents.shape[1:])
            candidates = self.generator(repeated_source, expanded_latents)
        repeated_labels = labels.repeat(count, 1, 1)

        was_training = student.training
        student.eval()
        teacher.eval()
        difficulty, teacher_candidates = [], []
        for chunk in candidates.split(self.candidate_chunk):
            difficulty.append(student(chunk)["out"])
            teacher_candidates.append(teacher(chunk)["out"])
        difficulty_logits = torch.cat(difficulty)
        teacher_candidate_logits = torch.cat(teacher_candidates)
        source_teacher_logits = teacher(source)["out"]
        if was_training:
            student.train()

        losses = segmentation_loss_per_sample(difficulty_logits, repeated_labels).view(count, batch_size)
        boundary_distance = boundary_visibility_distance(
            repeated_source, candidates, repeated_labels).view(count, batch_size)
        mask_distance = soft_mask_distance(
            source_teacher_logits.repeat(count, 1, 1, 1), teacher_candidate_logits).view(count, batch_size)
        if self.topology_guard is None:
            topology_distance = losses.new_zeros(count, batch_size)
        else:
            topology_distance = self.topology_guard.distance(
                repeated_labels, teacher_candidate_logits).view(count, batch_size)
        cheap_valid = ((boundary_distance <= self.boundary_threshold) &
                       (mask_distance <= self.mask_threshold))
        if self.topology_guard is not None:
            cheap_valid &= topology_distance <= self.topology_guard.threshold
        flat = candidates.view(count, batch_size, *source.shape[1:])
        cheap_scores = losses.masked_fill(~cheap_valid, float("-inf"))
        topk = count if self.exact_feature_search else min(self.dino_topk, count)
        _, top_indices = cheap_scores.topk(topk, dim=0)
        batch_indices = torch.arange(batch_size, device=source.device)
        top_candidates = flat[top_indices, batch_indices[None]]

        source_features = self.feature_guard.spatial_features(source)
        feature_distance = self.feature_guard.streamed_correspondence_distance(
            source_features, top_candidates.reshape(-1, *source.shape[1:]), batch_size
        ).view(topk, batch_size)
        top_cheap_valid = cheap_valid.gather(0, top_indices)
        valid = top_cheap_valid & (feature_distance <= self.feature_threshold)
        prompt_distance = feature_distance.new_zeros(topk, batch_size)
        if self.prompt_guard is not None:
            prompt_distance = self.prompt_guard.distance(
                top_candidates.reshape(-1, *source.shape[1:]),
                labels.repeat(topk, 1, 1), teacher_candidate_logits.shape[1]
            ).view(topk, batch_size)
            valid &= prompt_distance <= self.prompt_guard.threshold
        full_valid = torch.zeros_like(cheap_valid)
        full_valid.scatter_(0, top_indices, valid)
        if self.qualification_mode == "none":
            best_index = losses.argmax(dim=0)
            batch_indices = torch.arange(batch_size, device=source.device)
            selected = flat[best_index, batch_indices]
            selected_alpha = source.new_tensor(self.alphas).repeat(len(self.generator.directions))[best_index]
            all_feature_distance = self.feature_guard.streamed_correspondence_distance(
                source_features, candidates, batch_size).view(count, batch_size)
            stats = {
                "cheap_valid_fraction": float(cheap_valid.float().mean().cpu()),
                "valid_fraction": 1.0, "fallback_fraction": 0.0,
                "used_candidate_fraction": 1.0,
                "hypothetical_guard_pass_fraction": float((cheap_valid & (all_feature_distance <= self.feature_threshold)).float().mean().cpu()),
                "mean_alpha": float(selected_alpha.mean().cpu()),
                "mean_selected_difficulty": float(losses[best_index, batch_indices].mean().cpu()),
                "mean_feature_distance": float(feature_distance[valid].mean().cpu()) if valid.any() else 0.0,
                "mean_mask_distance": float(mask_distance[cheap_valid].mean().cpu()) if cheap_valid.any() else 0.0,
                "mean_boundary_distance": float(boundary_distance[cheap_valid].mean().cpu()) if cheap_valid.any() else 0.0,
                "mean_topology_distance": float(topology_distance[cheap_valid].mean().cpu()) if cheap_valid.any() else 0.0,
                "mean_prompt_distance": float(prompt_distance[valid].mean().cpu()) if valid.any() else 0.0,
                "candidate_count": float(count), "batch_size": float(batch_size),
            }
            for alpha_index, alpha in enumerate(self.alphas):
                stats["selected_alpha_{:0.3f}".format(alpha)] = float((best_index % len(self.alphas) == alpha_index).float().mean().cpu())
            return selected.detach(), stats
        selected = source.clone()
        best_index = torch.zeros(batch_size, device=source.device, dtype=torch.long)
        has_valid = torch.zeros(batch_size, device=source.device, dtype=torch.bool)
        for rank in range(topk):
            take = valid[rank] & ~has_valid
            selected[take] = top_candidates[rank, take]
            best_index[take] = top_indices[rank, take]
            has_valid |= take
        no_valid = ~has_valid
        selected_alpha = source.new_tensor(self.alphas).repeat(len(self.generator.directions))
        selected_alpha = selected_alpha[best_index]
        selected_alpha[no_valid] = 0.0
        selected_direction = best_index // len(self.alphas)
        selected_direction[no_valid] = 0
        stats = {
            "cheap_valid_fraction": float(cheap_valid.float().mean().cpu()),
            "valid_fraction": float(has_valid.float().mean().cpu()),
            "fallback_fraction": float(no_valid.float().mean().cpu()),
            "used_candidate_fraction": float(has_valid.float().mean().cpu()),
            "hypothetical_guard_pass_fraction": float(valid.float().mean().cpu()),
            "mean_alpha": float(selected_alpha.mean().cpu()),
            "mean_selected_difficulty": float(losses[best_index, batch_indices][has_valid].mean().cpu()) if has_valid.any() else 0.0,
            "mean_feature_distance": float(feature_distance[valid].mean().cpu()) if valid.any() else 0.0,
            "mean_mask_distance": float(mask_distance[cheap_valid].mean().cpu()) if cheap_valid.any() else 0.0,
            "mean_boundary_distance": float(boundary_distance[cheap_valid].mean().cpu()) if cheap_valid.any() else 0.0,
            "mean_topology_distance": float(topology_distance[cheap_valid].mean().cpu()) if cheap_valid.any() else 0.0,
            "mean_prompt_distance": float(prompt_distance[valid].mean().cpu()) if valid.any() else 0.0,
            "candidate_count": float(count), "batch_size": float(batch_size),
        }
        for alpha_index, alpha in enumerate(self.alphas):
            stats["selected_alpha_{:0.3f}".format(alpha)] = float(((selected_alpha == alpha) & has_valid).float().mean().cpu())
        if not return_details:
            return selected.detach(), stats

        alpha_indices = torch.arange(len(self.alphas), device=source.device)[:, None]
        path_indices = selected_direction[None] * len(self.alphas) + alpha_indices
        path_valid = full_valid.gather(0, path_indices)
        if hasattr(self.generator, "render_selected_path"):
            path_images = self.generator.render_selected_path(
                source, selected_direction, self.alphas)
        else:
            directions = self.generator.normalized_directions()[selected_direction]
            path_images = torch.stack([
                self.generator(source, directions * alpha) for alpha in self.alphas
            ])
        details = {
            "path_images": path_images.detach(),
            "path_valid": path_valid,
            "selected_direction": selected_direction,
            "selected_alpha": selected_alpha,
        }
        return selected.detach(), stats, details


def update_direction_bank(student, generator, optimizer, source, labels, alpha=1.0,
                          orthogonality_weight=0.1, orthogonalize=False):
    was_training = student.training
    student.eval()
    trainable_state = [parameter.requires_grad for parameter in student.parameters()]
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    count = generator.directions.shape[0]
    batch_size = source.shape[0]
    optimizer.zero_grad()
    mean_losses = []
    for direction_index in range(count):
        if hasattr(generator, "render_direction"):
            candidates = generator.render_direction(
                source, direction_index, alpha)
        else:
            direction = generator.normalized_directions()[direction_index]
            latents = direction[None].expand(batch_size, *direction.shape) * alpha
            candidates = generator(source, latents)
        loss = segmentation_loss_per_sample(student(candidates)["out"], labels).mean()
        (-loss / count).backward()
        mean_losses.append(loss.detach())
    (orthogonality_weight * generator.orthogonality_loss()).backward()
    optimizer.step()
    generator.project_directions(orthogonalize=orthogonalize)
    for parameter, requires_grad in zip(student.parameters(), trainable_state):
        parameter.requires_grad_(requires_grad)
    if was_training:
        student.train()
    return float(torch.stack(mean_losses).mean().cpu())
