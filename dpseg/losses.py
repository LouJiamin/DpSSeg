"""Foreground soft Dice loss for the main segmentation head."""
import torch
import torch.nn.functional as F


def foreground_dice_loss(logits, labels):
    """Per-image soft Dice on foreground probabilities and binary masks."""
    probability = torch.softmax(logits.float(), dim=1)[:, 1].flatten(1)
    target = labels.float().flatten(1)
    intersection = (probability * target).sum(dim=1)
    denominator = probability.sum(dim=1) + target.sum(dim=1)
    return (1 - (2 * intersection + 1) / (denominator + 1)).mean()
