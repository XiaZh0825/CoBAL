import os
import numpy as np
from PIL import Image
import torch
from datasets import (
    CITYSCAPES_CLASSES,
    SMALL_THIN_IDS,
    VOC_CLASSES,
    VOC_SMALL_THIN_IDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

# 标准 Cityscapes 19 类调色板（用于论文可视化对比图）
CITYSCAPES_PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
    [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70],
    [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32],
], dtype=np.uint8)


def _build_voc_palette(n: int = 21) -> np.ndarray:
    """官方 PASCAL VOC 标准位运算调色板"""
    palette = np.zeros((n, 3), dtype=np.uint8)
    for j in range(n):
        lab = j
        r = g = b = 0
        i = 0
        while lab:
            r |= (((lab >> 0) & 1) << (7 - i))
            g |= (((lab >> 1) & 1) << (7 - i))
            b |= (((lab >> 2) & 1) << (7 - i))
            i += 1
            lab >>= 3
        palette[j] = [r, g, b]
    return palette


VOC_PALETTE = _build_voc_palette(21)


def get_dataset_palette(dataset: str) -> np.ndarray:
    return VOC_PALETTE if dataset.lower() == "voc" else CITYSCAPES_PALETTE


class SegmentationMetrics:
    def __init__(
        self,
        num_classes: int = 19,
        ignore_index: int = 255,
        class_names=None,
        small_thin_ids=None,
    ):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        if class_names is not None:
            self.class_names = list(class_names)
        elif num_classes == 21:
            self.class_names = list(VOC_CLASSES)
        else:
            self.class_names = list(CITYSCAPES_CLASSES[:num_classes])

        if small_thin_ids is not None:
            self.small_thin_ids = list(small_thin_ids)
        elif num_classes == 21:
            self.small_thin_ids = list(VOC_SMALL_THIN_IDS)
        else:
            self.small_thin_ids = list(SMALL_THIN_IDS)

        self.conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        preds = preds.detach().cpu().numpy().reshape(-1)
        targets = targets.detach().cpu().numpy().reshape(-1)
        valid = (targets >= 0) & (targets < self.num_classes) & (targets != self.ignore_index)
        hist = np.bincount(
            self.num_classes * targets[valid] + preds[valid],
            minlength=self.num_classes ** 2,
        ).reshape(self.num_classes, self.num_classes)
        self.conf_mat += hist

    def compute(self) -> dict:
        diag = np.diag(self.conf_mat).astype(np.float64)
        union = self.conf_mat.sum(axis=1) + self.conf_mat.sum(axis=0) - diag
        ious = np.where(union > 0, diag / np.maximum(union, 1.0), np.nan)
        miou = float(np.nanmean(ious) * 100.0)
        valid_st = [i for i in self.small_thin_ids if i < self.num_classes]
        small_thin_miou = float(np.nanmean(ious[valid_st]) * 100.0) if valid_st else miou

        res = {
            "mIoU": round(miou, 2),
            "small_thin_mIoU": round(small_thin_miou, 2),
        }
        for c_id, name in enumerate(self.class_names):
            val = ious[c_id]
            res[f"IoU_{name}"] = round(float(val * 100.0), 2) if not np.isnan(val) else 0.0
        return res


def colorize_mask(mask_np: np.ndarray, palette: np.ndarray = CITYSCAPES_PALETTE) -> np.ndarray:
    h, w = mask_np.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = (mask_np >= 0) & (mask_np < len(palette))
    rgb[valid] = palette[mask_np[valid]]
    return rgb


def save_qualitative_triptych(
    img_t: torch.Tensor,
    gt_t: torch.Tensor,
    pred_t: torch.Tensor,
    out_path: str,
    palette: np.ndarray = CITYSCAPES_PALETTE,
):
    """保存 [原图 | GT | 预测] 横向拼图，直接用于论文定性分析"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img_t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    img_u8 = (img * 255).astype(np.uint8)
    gt_rgb = colorize_mask(gt_t.cpu().numpy(), palette=palette)
    pred_rgb = colorize_mask(pred_t.cpu().numpy(), palette=palette)
    panel = np.concatenate([img_u8, gt_rgb, pred_rgb], axis=1)
    Image.fromarray(panel).save(out_path)