import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


def _sharpen(probs: torch.Tensor, temperature: float, eps: float = 1e-7) -> torch.Tensor:
    """Eq. (2) 数值稳定对数空间实现"""
    log_p = torch.log(probs.float().clamp(min=eps))
    return F.softmax(log_p / temperature, dim=1)


def _pixel_entropy(probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = probs.float().clamp(min=eps)
    return -(p * torch.log(p)).sum(dim=1)  # (B, H, W)


def _orig_transform(x: torch.Tensor, k: int) -> torch.Tensor:
    """原论文三种自逆几何变换：水平翻转 / 垂直翻转 / 转置"""
    if k == 0:
        return torch.flip(x, dims=[-1])
    elif k == 1:
        return torch.flip(x, dims=[-2])
    elif k == 2:
        return torch.transpose(x, -2, -1).contiguous()
    raise ValueError(k)


def _resize_to_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    h, w = x.shape[-2:]
    nh = max(32, int(round(h * scale / 32.0)) * 32)
    nw = max(32, int(round(w * scale / 32.0)) * 32)
    return F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)


def _spatial_aggregate(score_map: torch.Tensor, aux_mask: torch.Tensor = None) -> torch.Tensor:
    """
    空间聚合：
      - 若传入浮点型有效区域二值掩码 (mode='pool'，仅由图像宽高决定，零标签访问)，
        仅在真实非补边像素上求均值，消除 VOC 不同长宽比补边面积差异；
      - 否则直接全图求均值（与原 Cityscapes 行为完全一致）。
    """
    if aux_mask is not None and aux_mask.dtype.is_floating_point:
        v = aux_mask.to(score_map.device, non_blocking=True)
        return (score_map * v).sum(dim=(1, 2)) / v.sum(dim=(1, 2)).clamp(min=1.0)
    return score_map.mean(dim=(1, 2))


# ======================== 1. 无标注一致性损失 ========================

def compute_cals_orig_loss(model: nn.Module, imgs_weak: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """严格复现原版 CALS：水平翻转+垂直翻转+转置，无置信度门控 MSE"""
    probs_list, sharp_list = [], []
    for k in range(3):
        logits_aug = model(_orig_transform(imgs_weak, k))
        logits_rev = _orig_transform(logits_aug, k)
        probs = F.softmax(logits_rev.float(), dim=1)
        probs_list.append(probs)
        sharp_list.append(_sharpen(probs, temperature))

    target_avg = torch.stack(sharp_list, dim=0).mean(dim=0).detach()
    loss = sum((p - target_avg).pow(2).sum(dim=1).mean() for p in probs_list) / 3.0
    return loss


def compute_cals_pp_loss(
    model: nn.Module,
    imgs_weak: torch.Tensor,
    imgs_strong: torch.Tensor,
    temperature: float = 0.5,
    conf_thresh: float = 0.7,
    use_gate: bool = True,
) -> torch.Tensor:
    """
    升级版 CALS++：
    - 弱视角（原图 + 水平翻转）无梯度生成平均概率并锐化 -> 目标分布 p_tilde
    - 强视角（0.75x + 1.25x 多尺度强增强）带梯度对齐至目标分布
    - 置信度门控（max_c p_bar > tau）抑制早期确认偏误
    """
    h, w = imgs_weak.shape[-2:]

    with torch.no_grad():
        logits_w0 = model(imgs_weak)
        logits_w1 = torch.flip(model(torch.flip(imgs_weak, dims=[-1])), dims=[-1])
        p_bar = 0.5 * (F.softmax(logits_w0.float(), dim=1) + F.softmax(logits_w1.float(), dim=1))
        conf, _ = p_bar.max(dim=1)  # (B, H, W)
        mask = (conf >= conf_thresh).float() if use_gate else torch.ones_like(conf)
        target_sharp = _sharpen(p_bar, temperature).detach()

    valid_pixels = mask.sum()
    if valid_pixels < 1.0:
        return imgs_weak.new_tensor(0.0)

    losses = []
    for scale in (0.75, 1.25):
        x_s = _resize_to_scale(imgs_strong, scale)
        logits_s = model(x_s)
        logits_s = F.interpolate(logits_s, size=(h, w), mode="bilinear", align_corners=False)
        p_s = F.softmax(logits_s.float(), dim=1)
        pix_l2 = (p_s - target_sharp).pow(2).sum(dim=1)  # (B, H, W)
        losses.append((pix_l2 * mask).sum() / valid_pixels)

    return 0.5 * (losses[0] + losses[1])


# ======================== 2. 多样性采样（K-Center Greedy） ========================

def k_center_greedy(embeddings: np.ndarray, budget: int, seed_embeddings: np.ndarray = None) -> list:
    """
    L2 归一化特征上的贪心最远点采样：
    - 当传入 seed_embeddings（已标注集特征）时，为标准 Core-set 算法
    - 当不传 seed_embeddings 时，默认从候选池第 0 个（即得分最高样本）出发做去冗余
    """
    n = embeddings.shape[0]
    budget = min(budget, n)
    emb = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)

    if seed_embeddings is not None and len(seed_embeddings) > 0:
        seed = seed_embeddings / np.maximum(np.linalg.norm(seed_embeddings, axis=1, keepdims=True), 1e-8)
        sim = emb @ seed.T
        min_dist = (1.0 - sim).min(axis=1)
        selected = []
    else:
        selected = [0]
        min_dist = 1.0 - (emb @ emb[0])

    min_dist[selected] = -1.0
    while len(selected) < budget:
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        dist_new = 1.0 - (emb @ emb[nxt])
        min_dist = np.minimum(min_dist, dist_new)
        min_dist[selected] = -1.0

    return selected


# ======================== 3. 统一主动学习选样入口 ========================

@torch.no_grad()
def select_samples(
    method: str,
    model: nn.Module,
    eval_dataset,
    labeled_indices: list,
    unlabeled_indices: list,
    budget: int,
    batch_size: int,
    device: torch.device,
    class_weights: torch.Tensor = None,
    temperature: float = 0.5,
    use_jsd: bool = True,
    use_rare_weight: bool = True,
    use_diversity: bool = True,
    cand_ratio: float = 2.0,
    mc_runs: int = 5,
):
    budget = min(budget, len(unlabeled_indices))

    if method == "random":
        chosen = random.sample(unlabeled_indices, budget)
        chosen_set = set(chosen)
        remain = [i for i in unlabeled_indices if i not in chosen_set]
        return chosen, remain

    u_loader = DataLoader(
        Subset(eval_dataset, unlabeled_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    if method == "coreset":
        model.eval()
        u_embs = []
        for imgs, _, _ in tqdm(u_loader, desc="Core-set (Unlabeled)", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, gap = model(imgs, return_features=True)
            u_embs.append(gap.cpu().numpy())
        u_embs = np.concatenate(u_embs, axis=0)

        l_loader = DataLoader(
            Subset(eval_dataset, labeled_indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        l_embs = []
        for imgs, _, _ in tqdm(l_loader, desc="Core-set (Labeled)", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, gap = model(imgs, return_features=True)
            l_embs.append(gap.cpu().numpy())
        l_embs = np.concatenate(l_embs, axis=0)

        local_sel = k_center_greedy(u_embs, budget, seed_embeddings=l_embs)
        chosen = [unlabeled_indices[i] for i in local_sel]
        chosen_set = set(chosen)
        remain = [i for i in unlabeled_indices if i not in chosen_set]
        return chosen, remain

    all_scores = []
    all_embs = []
    cw = class_weights.to(device).view(1, -1, 1, 1) if class_weights is not None else None

    if method == "qbc":
        model.enable_mc_dropout()
    else:
        model.eval()

    for imgs, valid_masks, _ in tqdm(u_loader, desc=f"Selecting ({method})", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        h, w = imgs.shape[-2:]

        if method == "entropy":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs)
            probs = F.softmax(logits.float(), dim=1)
            scores = _spatial_aggregate(_pixel_entropy(probs), valid_masks)

        elif method == "qbc":
            probs_runs = []
            for _ in range(mc_runs):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(imgs)
                probs_runs.append(F.softmax(logits.float(), dim=1))
            p_mean = torch.stack(probs_runs, dim=0).mean(dim=0)
            mi = (_pixel_entropy(p_mean) - sum(_pixel_entropy(p) for p in probs_runs) / mc_runs).clamp(min=0.0)
            scores = _spatial_aggregate(mi, valid_masks)

        elif method == "cals_orig":
            ents = []
            for k in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_aug = model(_orig_transform(imgs, k))
                logits_rev = _orig_transform(logits_aug, k)
                p_sharp = _sharpen(F.softmax(logits_rev.float(), dim=1), temperature)
                ents.append(_pixel_entropy(p_sharp))
            scores = _spatial_aggregate(torch.stack(ents, dim=0).sum(dim=0), valid_masks)

        elif method == "cals_pp":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_0, gap = model(imgs, return_features=True)
                logits_1 = torch.flip(model(torch.flip(imgs, dims=[-1])), dims=[-1])
                logits_2 = F.interpolate(
                    model(_resize_to_scale(imgs, 0.75)), size=(h, w), mode="bilinear", align_corners=False
                )
                logits_3 = F.interpolate(
                    model(_resize_to_scale(imgs, 1.25)), size=(h, w), mode="bilinear", align_corners=False
                )

            p_views = [F.softmax(l.float(), dim=1) for l in (logits_0, logits_1, logits_2, logits_3)]
            p_bar = sum(p_views) / 4.0

            if use_jsd:
                uncert_map = (_pixel_entropy(p_bar) - sum(_pixel_entropy(p) for p in p_views) / 4.0).clamp(min=0.0)
            else:
                uncert_map = _pixel_entropy(p_bar)

            if use_rare_weight and cw is not None:
                rare_map = (p_bar * cw).sum(dim=1)
                scores = _spatial_aggregate(rare_map * uncert_map, valid_masks)
            else:
                scores = _spatial_aggregate(uncert_map, valid_masks)

            if use_diversity:
                all_embs.append(gap.cpu().numpy())
        else:
            raise ValueError(f"Unknown method: {method}")

        all_scores.append(scores.cpu().numpy())

    all_scores = np.concatenate(all_scores, axis=0)
    sorted_desc = np.argsort(all_scores)[::-1]

    if method == "cals_pp" and use_diversity:
        all_embs = np.concatenate(all_embs, axis=0)
        cand_k = min(len(unlabeled_indices), max(budget, int(round(budget * cand_ratio))))
        cand_idx = sorted_desc[:cand_k]
        sub_sel = k_center_greedy(all_embs[cand_idx], budget, seed_embeddings=None)
        local_sel = [int(cand_idx[i]) for i in sub_sel]
    else:
        local_sel = [int(i) for i in sorted_desc[:budget]]

    chosen = [unlabeled_indices[i] for i in local_sel]
    chosen_set = set(chosen)
    remain = [i for i in unlabeled_indices if i not in chosen_set]
    return chosen, remain