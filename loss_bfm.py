import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_boundary_target(target, radius=2):
    mask = (target == 1).float().unsqueeze(1)
    kernel_size = 2 * radius + 1
    dilation = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=radius)
    erosion = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=radius)
    return torch.clamp(dilation - erosion, 0.0, 1.0)


def smooth_binary_target(target, smoothing=0.0, kernel_size=3):
    if smoothing <= 0:
        return target
    padding = kernel_size // 2
    local_mean = F.avg_pool2d(target, kernel_size=kernel_size, stride=1, padding=padding)
    return torch.clamp((1.0 - smoothing) * target + smoothing * local_mean, 0.0, 1.0)


def build_high_frequency_mask(height, width, cutoff, sharpness, device, dtype):
    fy = torch.fft.fftfreq(height, device=device, dtype=dtype).view(height, 1)
    fx = torch.fft.rfftfreq(width, device=device, dtype=dtype).view(1, width // 2 + 1)
    radius = torch.sqrt(fy.square() + fx.square())
    return torch.sigmoid((radius - cutoff) * sharpness).view(1, 1, height, width // 2 + 1)


def lovasz_grad(gt_sorted):
    total_positive = gt_sorted.sum()
    intersection = total_positive - gt_sorted.float().cumsum(0)
    union = total_positive + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / torch.clamp(union, min=1e-6)
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def mean_loss(losses, device):
    losses = [loss for loss in losses if loss is not None]
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def lovasz_softmax_flat(probs, labels, classes="present"):
    if probs.numel() == 0:
        return probs.sum()
    num_classes = probs.size(1)
    losses = []
    for class_index in range(num_classes):
        foreground = (labels == class_index).float()
        if classes == "present" and foreground.sum() == 0:
            continue
        errors = (foreground - probs[:, class_index]).abs()
        errors_sorted, permutation = torch.sort(errors, descending=True)
        foreground_sorted = foreground[permutation]
        losses.append(torch.dot(errors_sorted, lovasz_grad(foreground_sorted)))
    return mean_loss(losses, probs.device)


class BFMMineLoss(nn.Module):
    def __init__(
        self,
        alpha=0.72,
        smooth=1e-5,
        power=0.5,
        label_smoothing=0.03,
        boundary_radius=2,
        boundary_weight=0.28,
        boundary_weight_start=0.08,
        boundary_warmup_epochs=80,
        boundary_target_smoothing=0.25,
        lovasz_weight=0.18,
        frequency_weight=0.0,
        frequency_cutoff=0.25,
        frequency_sharpness=32.0,
        frequency_size=256,
        aux_loss_weight=0.10,
    ):
        super().__init__()
        self.alpha = alpha
        self.smooth = smooth
        self.power = power
        self.label_smoothing = label_smoothing
        self.boundary_radius = boundary_radius
        self.boundary_weight = boundary_weight
        self.boundary_weight_start = boundary_weight_start
        self.boundary_warmup_epochs = boundary_warmup_epochs
        self.boundary_target_smoothing = boundary_target_smoothing
        self.lovasz_weight = lovasz_weight
        self.frequency_weight = frequency_weight
        self.frequency_cutoff = frequency_cutoff
        self.frequency_sharpness = frequency_sharpness
        self.frequency_size = frequency_size
        self.aux_loss_weight = aux_loss_weight
        self.boundary_bce = nn.BCEWithLogitsLoss()
        self.current_epoch = 1
        self.max_epochs = 1

    def set_epoch(self, epoch, max_epochs=None):
        self.current_epoch = max(int(epoch), 1)
        if max_epochs is not None:
            self.max_epochs = max(int(max_epochs), 1)

    def _scheduled_boundary_weight(self):
        if self.boundary_warmup_epochs <= 1:
            return self.boundary_weight
        progress = min(1.0, max(0.0, (self.current_epoch - 1) / float(self.boundary_warmup_epochs)))
        eased = 0.5 * (1.0 - math.cos(math.pi * progress))
        return self.boundary_weight_start + (self.boundary_weight - self.boundary_weight_start) * eased

    def _class_weights(self, target):
        class_counts = torch.bincount(target.reshape(-1), minlength=2).float()
        class_counts = torch.clamp(class_counts, min=1.0)
        weights = 1.0 / class_counts.pow(self.power)
        weights = weights / torch.clamp(weights.mean(), min=1e-6)
        return weights.to(device=target.device)

    def _soft_cross_entropy(self, logits, target, weights):
        num_classes = logits.shape[1]
        log_probs = F.log_softmax(logits, dim=1)
        one_hot = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
        if self.label_smoothing > 0:
            target_dist = one_hot * (1.0 - self.label_smoothing) + self.label_smoothing / num_classes
        else:
            target_dist = one_hot
        class_weights = weights.view(1, num_classes, 1, 1)
        return -(target_dist * log_probs * class_weights).sum(dim=1).mean()

    def _dice_loss(self, logits, target, weights):
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()
        dice_loss = logits.new_tensor(0.0)
        for class_index in range(2):
            pred_cls = probs[:, class_index]
            target_cls = one_hot[:, class_index]
            intersection = (pred_cls * target_cls).sum(dim=(1, 2))
            union = pred_cls.sum(dim=(1, 2)) + target_cls.sum(dim=(1, 2))
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_loss = dice_loss + (1.0 - dice).mean() * weights[class_index]
        return dice_loss / torch.clamp(weights.sum(), min=1e-6)

    def _lovasz_loss(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        probs_flat = probs.permute(0, 2, 3, 1).reshape(-1, probs.shape[1])
        labels_flat = target.reshape(-1)
        return lovasz_softmax_flat(probs_flat, labels_flat, classes="present")

    def _segmentation_loss(self, logits, target):
        if logits.shape[1] != 2:
            raise ValueError("BFMMineLoss expects two-class logits.")
        weights = self._class_weights(target)
        ce = self._soft_cross_entropy(logits, target, weights)
        dice = self._dice_loss(logits, target, weights)
        lovasz = self._lovasz_loss(logits, target)
        return self.alpha * ce + (1.0 - self.alpha) * dice + self.lovasz_weight * lovasz

    def _boundary_loss(self, boundary_logits, target):
        boundary_target = make_boundary_target(target, radius=self.boundary_radius)
        boundary_target = smooth_binary_target(
            boundary_target,
            smoothing=self.boundary_target_smoothing,
            kernel_size=3,
        )
        bce = self.boundary_bce(boundary_logits, boundary_target)
        boundary_prob = torch.sigmoid(boundary_logits)
        intersection = (boundary_prob * boundary_target).sum(dim=(1, 2, 3))
        union = boundary_prob.sum(dim=(1, 2, 3)) + boundary_target.sum(dim=(1, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return bce + (1.0 - dice).mean()

    def _frequency_loss(self, logits, target):
        prob = torch.softmax(logits, dim=1)[:, 1:2]
        target_mask = (target == 1).float().unsqueeze(1)

        height, width = prob.shape[-2:]
        max_size = max(height, width)
        if self.frequency_size and max_size > self.frequency_size:
            scale = self.frequency_size / float(max_size)
            new_size = (max(8, int(round(height * scale))), max(8, int(round(width * scale))))
            prob = F.interpolate(prob, size=new_size, mode="bilinear", align_corners=False)
            target_mask = F.interpolate(target_mask, size=new_size, mode="bilinear", align_corners=False)

        height, width = prob.shape[-2:]
        prob = prob.float()
        target_mask = target_mask.float()
        pred_spectrum = torch.fft.rfft2(prob, dim=(-2, -1), norm="ortho")
        target_spectrum = torch.fft.rfft2(target_mask, dim=(-2, -1), norm="ortho")
        high_mask = build_high_frequency_mask(
            height,
            width,
            cutoff=self.frequency_cutoff,
            sharpness=self.frequency_sharpness,
            device=logits.device,
            dtype=torch.float32,
        )
        pred_amp = torch.log1p(torch.abs(pred_spectrum))
        target_amp = torch.log1p(torch.abs(target_spectrum))
        return F.l1_loss(pred_amp * high_mask, target_amp * high_mask)

    def forward(self, prediction, target, return_dict=False):
        if isinstance(prediction, dict):
            logits = prediction["seg_logits"]
            boundary_logits = prediction.get("boundary_logits")
            aux_seg_logits = prediction.get("aux_seg_logits")
        else:
            logits = prediction
            boundary_logits = None
            aux_seg_logits = None

        target = target.long()
        seg_loss = self._segmentation_loss(logits, target)
        if aux_seg_logits is not None and self.aux_loss_weight > 0:
            aux_loss = self._segmentation_loss(aux_seg_logits, target)
        else:
            aux_loss = logits.new_tensor(0.0)
        if self.frequency_weight > 0:
            freq_loss = self._frequency_loss(logits, target)
        else:
            freq_loss = logits.new_tensor(0.0)
        if boundary_logits is None:
            boundary_loss = logits.new_tensor(0.0)
        else:
            boundary_loss = self._boundary_loss(boundary_logits, target)

        boundary_weight = self._scheduled_boundary_weight()
        total = (
            seg_loss
            + self.aux_loss_weight * aux_loss
            + boundary_weight * boundary_loss
            + self.frequency_weight * freq_loss
        )
        if return_dict:
            return {
                "loss": total,
                "seg_loss": seg_loss,
                "aux_loss": aux_loss,
                "boundary_loss": boundary_loss,
                "frequency_loss": freq_loss,
                "boundary_weight": logits.new_tensor(boundary_weight),
            }
        return total
