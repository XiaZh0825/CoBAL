import os
import random
from glob import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# ======================== Cityscapes 元信息 ========================
CITYSCAPES_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence",
    "pole", "traffic light", "traffic sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

# Cityscapes 细小与细长目标类别索引（pole, traffic light, traffic sign, person, rider, bicycle）
SMALL_THIN_IDS = [5, 6, 7, 11, 12, 18]

# 官方 labelId (0~33) -> trainId (0~18, 忽略类=255) 查找表
ID_TO_TRAINID = np.full(256, 255, dtype=np.uint8)
_MAPPING = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4,
    17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14,
    28: 15, 31: 16, 32: 17, 33: 18,
}
for _k, _v in _MAPPING.items():
    ID_TO_TRAINID[_k] = _v

# ======================== PASCAL VOC 2012 Aug 元信息 ========================
VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train",
    "tvmonitor",
]

# VOC 细小与结构复杂难分类别索引（bicycle, bird, bottle, chair, diningtable, pottedplant）
VOC_SMALL_THIN_IDS = [2, 3, 5, 9, 11, 16]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VOC_PAD_RGB = (124, 116, 104)  # 近似 ImageNet 均值像素，补边后归一化约等于 0


def get_dataset_meta(dataset: str) -> dict:
    ds = dataset.lower()
    if ds == "cityscapes":
        return {
            "name": "cityscapes",
            "num_classes": 19,
            "class_names": CITYSCAPES_CLASSES,
            "small_thin_ids": SMALL_THIN_IDS,
            "default_root": "/data/datasets/cityscapes",
            "default_out_dir": "./outputs",
            "default_init_pct": 0.10,
            "default_step_pct": 0.05,
            "default_max_pct": 0.40,
            "default_epochs": 35,
        }
    elif ds == "voc":
        return {
            "name": "voc",
            "num_classes": 21,
            "class_names": VOC_CLASSES,
            "small_thin_ids": VOC_SMALL_THIN_IDS,
            "default_root": "/data/datasets/VOCdevkit/VOC2012",
            "default_out_dir": "./outputs_voc",
            "default_init_pct": 0.05,
            "default_step_pct": 0.05,
            "default_max_pct": 0.30,
            "default_epochs": 30,
        }
    raise ValueError(f"Unsupported dataset: {dataset}. Use 'cityscapes' or 'voc'.")


def resolve_cityscapes_split(root: str, split: str):
    """自动兼容 leftImg8bit 是否存在双层嵌套目录，并配对 gtFine 标签"""
    img_base = os.path.join(root, "leftImg8bit")
    if os.path.isdir(os.path.join(img_base, "leftImg8bit", split)):
        img_dir = os.path.join(img_base, "leftImg8bit", split)
    else:
        img_dir = os.path.join(img_base, split)

    gt_base = os.path.join(root, "gtFine")
    if os.path.isdir(os.path.join(gt_base, "gtFine", split)):
        gt_dir = os.path.join(gt_base, "gtFine", split)
    else:
        gt_dir = os.path.join(gt_base, split)

    img_paths = sorted(glob(os.path.join(img_dir, "*", "*_leftImg8bit.png")))
    if not img_paths:
        raise FileNotFoundError(f"未在 {img_dir} 找到 *_leftImg8bit.png，请检查路径！")

    pairs = []
    for ip in img_paths:
        city = os.path.basename(os.path.dirname(ip))
        stem = os.path.basename(ip).replace("_leftImg8bit.png", "")
        train_id_path = os.path.join(gt_dir, city, f"{stem}_gtFine_labelTrainIds.png")
        label_id_path = os.path.join(gt_dir, city, f"{stem}_gtFine_labelIds.png")
        if os.path.exists(train_id_path):
            pairs.append((ip, train_id_path, False))
        elif os.path.exists(label_id_path):
            pairs.append((ip, label_id_path, True))
        else:
            raise FileNotFoundError(f"找不到对应标签文件: {label_id_path}")
    return pairs


def resolve_voc_split(root: str, split: str):
    """
    解析 PASCAL VOC 2012 Aug 数据划分：
      - 自动兼容 root 指向 VOCdevkit 或 VOCdevkit/VOC2012
      - train: 优先读取 ImageSets/Segmentation/trainaug.txt (10,582 张) + SegmentationClassAug
      - val:   读取 ImageSets/Segmentation/val.txt (1,449 张) + SegmentationClass
    """
    voc_root = os.path.join(root, "VOC2012") if os.path.isdir(os.path.join(root, "VOC2012")) else root
    jpg_dir = os.path.join(voc_root, "JPEGImages")
    split_dir = os.path.join(voc_root, "ImageSets", "Segmentation")

    if split == "train":
        txt_path = os.path.join(split_dir, "trainaug.txt")
        mask_dir = os.path.join(voc_root, "SegmentationClassAug")
        if not os.path.exists(txt_path):
            raise FileNotFoundError(f"未找到增广划分列表: {txt_path}，请先运行 trainaug.txt 生成脚本！")
    elif split == "val":
        txt_path = os.path.join(split_dir, "val.txt")
        mask_dir = os.path.join(voc_root, "SegmentationClass")
        if not os.path.exists(txt_path):
            raise FileNotFoundError(f"未找到验证集划分列表: {txt_path}")
    else:
        raise ValueError(f"Unsupported VOC split: {split}")

    with open(txt_path, "r") as f:
        ids = [line.strip() for line in f if line.strip()]

    pairs = []
    for img_id in ids:
        ip = os.path.join(jpg_dir, f"{img_id}.jpg")
        mp = os.path.join(mask_dir, f"{img_id}.png")
        if not os.path.exists(ip):
            raise FileNotFoundError(f"缺少 VOC 原图: {ip}")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"缺少 VOC 掩码: {mp}")
        pairs.append((ip, mp, False))
    return pairs


def resolve_dataset_split(dataset: str, root: str, split: str):
    ds = dataset.lower()
    if ds == "cityscapes":
        return resolve_cityscapes_split(root, split)
    elif ds == "voc":
        return resolve_voc_split(root, split)
    raise ValueError(f"Unsupported dataset: {dataset}")


def load_mask_array(mask_path: str, need_remap: bool) -> np.ndarray:
    """直接以 uint8 读取原始索引值（兼容 mode=L 与调色板 mode=P，严禁对 mode=P 调用 convert('L')）"""
    arr = np.array(Image.open(mask_path), dtype=np.uint8)
    return ID_TO_TRAINID[arr] if need_remap else arr


def compute_class_weights(pairs: list, indices: list, gamma: float = 0.35, num_classes: int = 19) -> torch.Tensor:
    """根据当前已标注池 L_t 统计各类像素占比，计算平滑逆频率权重 w_c（自动向细小/长尾类倾斜）"""
    counts = np.zeros(num_classes, dtype=np.float64)
    for idx in indices:
        _, mask_path, need_remap = pairs[idx]
        mask = load_mask_array(mask_path, need_remap)
        valid = mask[mask < num_classes]
        if valid.size > 0:
            counts += np.bincount(valid, minlength=num_classes)

    freqs = counts / max(counts.sum(), 1.0)
    weights = np.power(freqs + 1e-4, -gamma)
    weights = weights / weights.mean()  # 均值归一化为 1.0，保持分数尺度稳定
    return torch.tensor(weights, dtype=torch.float32)


class CityscapesALDataset(Dataset):
    """
    mode:
      - 'train_labeled':   返回 (img_tensor, mask_tensor)
      - 'train_unlabeled': 返回 (img_weak_tensor, img_strong_tensor)（空间完全对齐，供一致性训练）
      - 'eval':            返回 (img_tensor, mask_tensor, image_stem)
      - 'pool':            返回 (img_tensor, valid_mask_float, image_stem)（零标签访问，供未标注池打分）
    """

    def __init__(
        self,
        pairs: list,
        mode: str = "eval",
        base_size=(512, 1024),   # (H, W)，均为 32 的倍数，0.75x/1.25x 依然整除 32
        crop_size: int = 512,
    ):
        self.pairs = pairs
        self.mode = mode
        self.base_h, self.base_w = base_size
        self.crop_size = crop_size

        self.strong_photo = T.Compose([
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
        ])
        self.light_photo = T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.05)], p=0.5)
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self):
        return len(self.pairs)

    def _random_scale_and_crop(self, img: Image.Image, mask: Image.Image = None):
        scale = random.uniform(0.75, 1.5)
        new_h = max(self.crop_size, int(round(self.base_h * scale)))
        new_w = max(self.crop_size, int(round(self.base_w * scale)))
        img = TF.resize(img, [new_h, new_w], interpolation=T.InterpolationMode.BILINEAR)
        if mask is not None:
            mask = TF.resize(mask, [new_h, new_w], interpolation=T.InterpolationMode.NEAREST)

        i, j, h, w = T.RandomCrop.get_params(img, output_size=(self.crop_size, self.crop_size))
        img = TF.crop(img, i, j, h, w)
        if mask is not None:
            mask = TF.crop(mask, i, j, h, w)

        if random.random() < 0.5:
            img = TF.hflip(img)
            if mask is not None:
                mask = TF.hflip(mask)
        return img, mask

    def __getitem__(self, idx):
        img_path, mask_path, need_remap = self.pairs[idx]
        img = Image.open(img_path).convert("RGB")
        stem = os.path.basename(img_path).replace("_leftImg8bit.png", "")

        if self.mode == "train_labeled":
            mask_arr = load_mask_array(mask_path, need_remap)
            mask = Image.fromarray(mask_arr, mode="L")
            img, mask = self._random_scale_and_crop(img, mask)
            img = self.light_photo(img)
            img_t = self.normalize(TF.to_tensor(img))
            mask_t = torch.from_numpy(np.array(mask, dtype=np.int64))
            return img_t, mask_t

        elif self.mode == "train_unlabeled":
            img, _ = self._random_scale_and_crop(img, None)
            img_weak = self.normalize(TF.to_tensor(img))
            img_strong = self.normalize(TF.to_tensor(self.strong_photo(img)))
            return img_weak, img_strong

        elif self.mode == "pool":
            img = TF.resize(img, [self.base_h, self.base_w], interpolation=T.InterpolationMode.BILINEAR)
            img_t = self.normalize(TF.to_tensor(img))
            valid_mask = torch.ones((self.base_h, self.base_w), dtype=torch.float32)
            return img_t, valid_mask, stem

        else:  # 'eval'
            mask_arr = load_mask_array(mask_path, need_remap)
            mask = Image.fromarray(mask_arr, mode="L")
            img = TF.resize(img, [self.base_h, self.base_w], interpolation=T.InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [self.base_h, self.base_w], interpolation=T.InterpolationMode.NEAREST)
            img_t = self.normalize(TF.to_tensor(img))
            mask_t = torch.from_numpy(np.array(mask, dtype=np.int64))
            return img_t, mask_t, stem


class VOCALDataset(Dataset):
    """
    PASCAL VOC 2012 Aug 专用 Dataset（保纵横比补边至 512x512，支持高速大 batch 验证与选样）：
      - 'train_labeled':   随机缩放(0.5x~2.0x) -> 不足 512 补均值/255 -> 512x512 随机裁剪 -> 水平翻转
      - 'train_unlabeled': 同空间几何变换后输出 (img_weak, img_strong)
      - 'eval':            若长边>512则等比缩放至512，右下补边至 512x512（掩码补 255 自动忽略），零拉伸失真
      - 'pool':            同 eval 补边，返回真实有效像素二值掩码 valid_mask（仅依赖原图尺寸，零标签泄露）
    """

    def __init__(self, pairs: list, mode: str = "eval", crop_size: int = 512, eval_size: int = 512):
        self.pairs = pairs
        self.mode = mode
        self.crop_size = crop_size
        self.eval_size = eval_size

        self.strong_photo = T.Compose([
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
        ])
        self.light_photo = T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.05)], p=0.5)
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self):
        return len(self.pairs)

    def _random_scale_pad_crop(self, img: Image.Image, mask: Image.Image = None):
        orig_w, orig_h = img.size
        scale = random.uniform(0.5, 2.0)
        new_h = max(32, int(round(orig_h * scale)))
        new_w = max(32, int(round(orig_w * scale)))
        img = TF.resize(img, [new_h, new_w], interpolation=T.InterpolationMode.BILINEAR)
        if mask is not None:
            mask = TF.resize(mask, [new_h, new_w], interpolation=T.InterpolationMode.NEAREST)

        pad_h = max(0, self.crop_size - new_h)
        pad_w = max(0, self.crop_size - new_w)
        if pad_h > 0 or pad_w > 0:
            # padding order: [left, top, right, bottom]
            img = TF.pad(img, [0, 0, pad_w, pad_h], fill=VOC_PAD_RGB)
            if mask is not None:
                mask = TF.pad(mask, [0, 0, pad_w, pad_h], fill=255)

        i, j, h, w = T.RandomCrop.get_params(img, output_size=(self.crop_size, self.crop_size))
        img = TF.crop(img, i, j, h, w)
        if mask is not None:
            mask = TF.crop(mask, i, j, h, w)

        if random.random() < 0.5:
            img = TF.hflip(img)
            if mask is not None:
                mask = TF.hflip(mask)
        return img, mask

    def _resize_and_pad_eval(self, img: Image.Image, mask: Image.Image = None):
        orig_w, orig_h = img.size
        max_side = max(orig_h, orig_w)
        if max_side > self.eval_size:
            ratio = self.eval_size / float(max_side)
            new_h = max(1, int(round(orig_h * ratio)))
            new_w = max(1, int(round(orig_w * ratio)))
            img = TF.resize(img, [new_h, new_w], interpolation=T.InterpolationMode.BILINEAR)
            if mask is not None:
                mask = TF.resize(mask, [new_h, new_w], interpolation=T.InterpolationMode.NEAREST)
        else:
            new_h, new_w = orig_h, orig_w

        pad_h = self.eval_size - new_h
        pad_w = self.eval_size - new_w
        if pad_h > 0 or pad_w > 0:
            img = TF.pad(img, [0, 0, pad_w, pad_h], fill=VOC_PAD_RGB)
            if mask is not None:
                mask = TF.pad(mask, [0, 0, pad_w, pad_h], fill=255)
        return img, mask, new_h, new_w

    def __getitem__(self, idx):
        img_path, mask_path, need_remap = self.pairs[idx]
        img = Image.open(img_path).convert("RGB")
        stem = os.path.splitext(os.path.basename(img_path))[0]

        if self.mode == "train_labeled":
            mask_arr = load_mask_array(mask_path, need_remap)
            mask = Image.fromarray(mask_arr, mode="L")
            img, mask = self._random_scale_pad_crop(img, mask)
            img = self.light_photo(img)
            img_t = self.normalize(TF.to_tensor(img))
            mask_t = torch.from_numpy(np.array(mask, dtype=np.int64))
            return img_t, mask_t

        elif self.mode == "train_unlabeled":
            img, _ = self._random_scale_pad_crop(img, None)
            img_weak = self.normalize(TF.to_tensor(img))
            img_strong = self.normalize(TF.to_tensor(self.strong_photo(img)))
            return img_weak, img_strong

        elif self.mode == "pool":
            img, _, valid_h, valid_w = self._resize_and_pad_eval(img, None)
            img_t = self.normalize(TF.to_tensor(img))
            valid_mask = torch.zeros((self.eval_size, self.eval_size), dtype=torch.float32)
            valid_mask[:valid_h, :valid_w] = 1.0
            return img_t, valid_mask, stem

        else:  # 'eval'
            mask_arr = load_mask_array(mask_path, need_remap)
            mask = Image.fromarray(mask_arr, mode="L")
            img, mask, _, _ = self._resize_and_pad_eval(img, mask)
            img_t = self.normalize(TF.to_tensor(img))
            mask_t = torch.from_numpy(np.array(mask, dtype=np.int64))
            return img_t, mask_t, stem


def build_al_dataset(dataset: str, pairs: list, mode: str, crop_size: int = 512):
    ds = dataset.lower()
    if ds == "cityscapes":
        return CityscapesALDataset(pairs, mode=mode, crop_size=crop_size)
    elif ds == "voc":
        return VOCALDataset(pairs, mode=mode, crop_size=crop_size, eval_size=crop_size)
    raise ValueError(f"Unsupported dataset: {dataset}")