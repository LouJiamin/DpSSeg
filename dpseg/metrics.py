"""Image-level IoU and thresholded IoU used in training diagnostics."""
import numpy as np

THRESHOLDS = np.arange(0.5, 0.96, 0.05)


def image_iou(pred, gt):
    """Compute IoU for a mask pair, assigning 1 when both masks are empty."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def image_tiou(pred, gt, thresholds=THRESHOLDS):
    """Return the fraction of thresholds exceeded and the underlying IoU."""
    iou = image_iou(pred, gt)
    return float((thresholds < iou).sum()) / len(thresholds), iou
