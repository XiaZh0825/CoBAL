import os
import json
import time
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from datasets import (
    get_dataset_meta,
    resolve_dataset_split,
    compute_class_weights,
    build_al_dataset,
)
from models import UnifiedSegModel
from metrics import SegmentationMetrics, save_qualitative_triptych, get_dataset_palette
from methods import compute_cals_orig_loss, compute_cals_pp_loss, select_samples


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_or_create_init_split(dataset: str, total_n: int, init_pct: float, seed: int, cache_dir: str):
    """确保同一数据集与 seed 下，所有对比方法从完全一致的初始标注集出发"""
    os.makedirs(cache_dir, exist_ok=True)
    split_file = os.path.join(cache_dir, f"{dataset}_init_{int(round(init_pct*100))}pct_seed{seed}.json")
    if os.path.exists(split_file):
        with open(split_file, "r") as f:
            data = json.load(f)
        return data["labeled"], data["unlabeled"]

    rng = random.Random(seed)
    all_idx = list(range(total_n))
    rng.shuffle(all_idx)
    n_init = int(round(total_n * init_pct))
    labeled = sorted(all_idx[:n_init])
    unlabeled = sorted(all_idx[n_init:])
    with open(split_file, "w") as f:
        json.dump({"labeled": labeled, "unlabeled": unlabeled}, f)
    return labeled, unlabeled


@torch.no_grad()
def evaluate(
    model,
    val_loader,
    device,
    meta: dict,
    palette: np.ndarray,
    save_vis_dir: str = None,
    max_vis: int = 8,
):
    model.eval()
    meter = SegmentationMetrics(
        num_classes=meta["num_classes"],
        ignore_index=255,
        class_names=meta["class_names"],
        small_thin_ids=meta["small_thin_ids"],
    )
    saved = 0
    for imgs, masks, stems in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(imgs)
        preds = logits.argmax(dim=1)
        meter.update(preds, masks)
        if save_vis_dir is not None and saved < max_vis:
            for b in range(imgs.size(0)):
                if saved >= max_vis:
                    break
                save_qualitative_triptych(
                    imgs[b], masks[b], preds[b],
                    os.path.join(save_vis_dir, f"{stems[b]}.png"),
                    palette=palette,
                )
                saved += 1
    return meter.compute()


def train_round(
    args,
    model,
    labeled_loader,
    unlabeled_loader,
    val_loader,
    device,
    meta: dict,
    palette: np.ndarray,
    round_tag: str,
):
    optimizer = model.build_optimizer(lr=args.lr)
    criterion_ce = nn.CrossEntropyLoss(ignore_index=255)
    steps_per_epoch = len(labeled_loader)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = min(steps_per_epoch * 2, total_steps // 5)

    use_semi = (
        unlabeled_loader is not None
        and len(unlabeled_loader) > 0
        and (
            args.method == "cals_orig"
            or (args.method == "cals_pp" and not args.no_consistency)
        )
    )

    best_metrics = {"mIoU": -1.0}
    best_state = None
    global_step = 0
    base_lr_val = args.lr or (6e-5 if args.arch == "segformer" else 1e-4)

    for epoch in range(args.epochs):
        model.train()
        if use_semi:
            ramp = min(1.0, (epoch + 1) / max(1, args.rampup_epochs))
            cur_lambda = args.cons_lambda * ramp
            u_iter = iter(unlabeled_loader)
        else:
            cur_lambda = 0.0
            u_iter = None

        ce_sum, cons_sum = 0.0, 0.0
        for imgs_l, masks_l in labeled_loader:
            if global_step < warmup_steps:
                lr_scale = (global_step + 1) / max(1, warmup_steps)
            else:
                progress = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_scale = max(0.01, (1.0 - progress) ** 0.9)
            for pg, base_lr in zip(optimizer.param_groups, [base_lr_val, base_lr_val * 10.0]):
                pg["lr"] = base_lr * lr_scale

            imgs_l = imgs_l.to(device, non_blocking=True)
            masks_l = masks_l.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_l = model(imgs_l)
                loss_ce = criterion_ce(logits_l, masks_l)

                if use_semi:
                    try:
                        imgs_u_weak, imgs_u_strong = next(u_iter)
                    except StopIteration:
                        u_iter = iter(unlabeled_loader)
                        imgs_u_weak, imgs_u_strong = next(u_iter)
                    imgs_u_weak = imgs_u_weak.to(device, non_blocking=True)
                    imgs_u_strong = imgs_u_strong.to(device, non_blocking=True)

                    if args.method == "cals_orig":
                        loss_cons = compute_cals_orig_loss(model, imgs_u_weak, args.temperature)
                    else:
                        loss_cons = compute_cals_pp_loss(
                            model, imgs_u_weak, imgs_u_strong,
                            temperature=args.temperature,
                            conf_thresh=args.conf_thresh,
                            use_gate=not args.no_gate,
                        )
                    loss = loss_ce + cur_lambda * loss_cons
                else:
                    loss_cons = imgs_l.new_tensor(0.0)
                    loss = loss_ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ce_sum += loss_ce.item()
            cons_sum += loss_cons.item()
            global_step += 1

        if (epoch + 1) >= max(1, args.epochs // 2) and ((epoch + 1) % args.eval_interval == 0 or (epoch + 1) == args.epochs):
            metrics = evaluate(model, val_loader, device, meta, palette)
            print(
                f"[{round_tag}] Ep {epoch+1:02d}/{args.epochs} | "
                f"CE={ce_sum/steps_per_epoch:.4f} Cons={cons_sum/steps_per_epoch:.4f} | "
                f"mIoU={metrics['mIoU']:.2f}% | SmallThin={metrics['small_thin_mIoU']:.2f}%"
            )
            if metrics["mIoU"] > best_metrics["mIoU"]:
                best_metrics = metrics
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return best_metrics


def parse_args():
    p = argparse.ArgumentParser("CB-CALS Active Learning for Semantic Segmentation (Cityscapes / PASCAL VOC)")
    p.add_argument("--dataset", type=str, default="cityscapes", choices=["cityscapes", "voc"])
    p.add_argument("--data_root", type=str, default=None, help="留空则按 --dataset 自动选择默认路径")
    p.add_argument("--arch", type=str, default="segformer", choices=["segformer", "deeplabv3plus"])
    p.add_argument("--method", type=str, default="cals_pp",
                   choices=["random", "entropy", "qbc", "coreset", "cals_orig", "cals_pp", "full"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None, help="留空则 Cityscapes=35, VOC=30")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--eval_interval", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=6)

    # AL 轮次设置（留空则 Cityscapes: 10%->40% 步长5%; VOC: 5%->30% 步长5%）
    p.add_argument("--init_pct", type=float, default=None)
    p.add_argument("--step_pct", type=float, default=None)
    p.add_argument("--max_pct", type=float, default=None)

    # CB-CALS 超参数与消融开关
    p.add_argument("--cons_lambda", type=float, default=1.0)
    p.add_argument("--rampup_epochs", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--conf_thresh", type=float, default=0.7)
    p.add_argument("--rare_gamma", type=float, default=0.35)
    p.add_argument("--cand_ratio", type=float, default=2.0)
    p.add_argument("--no_consistency", action="store_true", help="消融：关闭半监督一致性训练")
    p.add_argument("--no_gate", action="store_true", help="消融：关闭置信度门控")
    p.add_argument("--no_jsd", action="store_true", help="消融：筛选用普通熵替代 JSD")
    p.add_argument("--no_rare_weight", action="store_true", help="消融：关闭稀有/细小目标加权")
    p.add_argument("--no_diversity", action="store_true", help="消融：关闭两阶段多样性采样")

    p.add_argument("--exp_name", type=str, default=None)
    p.add_argument("--out_dir", type=str, default=None, help="留空则 Cityscapes=./outputs, VOC=./outputs_voc")
    p.add_argument("--smoke_test", action="store_true", help="快速冒烟测试（子集 + 2 epochs + 2 轮，不污染正式 splits）")
    return p.parse_args()


def main():
    args = parse_args()
    meta = get_dataset_meta(args.dataset)
    palette = get_dataset_palette(args.dataset)
    num_classes = meta["num_classes"]

    # 按数据集自动回填未显式指定的默认参数（完全向后兼容原 Cityscapes 命令）
    if args.data_root is None:
        args.data_root = meta["default_root"]
    if args.out_dir is None:
        args.out_dir = meta["default_out_dir"]
    if args.epochs is None:
        args.epochs = meta["default_epochs"]
    if args.init_pct is None:
        args.init_pct = meta["default_init_pct"]
    if args.step_pct is None:
        args.step_pct = meta["default_step_pct"]
    if args.max_pct is None:
        args.max_pct = meta["default_max_pct"]

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        args.epochs = 2
        args.eval_interval = 1
        args.max_pct = round(args.init_pct + args.step_pct, 4)

    exp_name = args.exp_name or f"{args.arch}_{args.method}_seed{args.seed}"
    if args.smoke_test and args.exp_name is None:
        exp_name = f"smoke_{exp_name}"
    save_dir = os.path.join(args.out_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_pairs = resolve_dataset_split(args.dataset, args.data_root, "train")
    val_pairs = resolve_dataset_split(args.dataset, args.data_root, "val")
    if args.smoke_test:
        train_pairs = train_pairs[: max(200, args.batch_size * 20)]
        val_pairs = val_pairs[: max(32, args.eval_batch_size * 4)]

    print(
        f"Dataset [{args.dataset}] loaded: train={len(train_pairs)}, val={len(val_pairs)}, "
        f"num_classes={num_classes} | Exp: {exp_name} | Out: {save_dir}"
    )

    ds_train_l = build_al_dataset(args.dataset, train_pairs, mode="train_labeled", crop_size=args.crop_size)
    ds_train_u = build_al_dataset(args.dataset, train_pairs, mode="train_unlabeled", crop_size=args.crop_size)
    ds_pool_eval = build_al_dataset(args.dataset, train_pairs, mode="pool", crop_size=args.crop_size)
    ds_val = build_al_dataset(args.dataset, val_pairs, mode="eval", crop_size=args.crop_size)

    val_loader = DataLoader(
        ds_val, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    dropout_p = 0.2 if args.method == "qbc" else 0.0

    # -------- 模式 A：100% 全监督上界 --------
    if args.method == "full":
        model = UnifiedSegModel(args.arch, num_classes=num_classes, dropout=0.0).to(device)
        full_loader = DataLoader(
            ds_train_l, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True,
        )
        metrics = train_round(args, model, full_loader, None, val_loader, device, meta, palette, "Full-100%")
        evaluate(model, val_loader, device, meta, palette, save_vis_dir=os.path.join(save_dir, "vis_100pct"))
        row = {"round": 0, "labeled_count": len(train_pairs), "labeled_pct": 100.0, **metrics}
        pd.DataFrame([row]).to_csv(os.path.join(save_dir, "results.csv"), index=False)
        torch.save(model.state_dict(), os.path.join(save_dir, "best_full.pt"))
        print(f"Finished Full-Supervised ({args.dataset}): mIoU={metrics['mIoU']:.2f}%")
        return

    # -------- 模式 B：主动学习迭代 --------
    split_cache_dir = os.path.join(args.out_dir, "splits_smoke" if args.smoke_test else "splits")
    labeled_idx, unlabeled_idx = get_or_create_init_split(
        args.dataset, len(train_pairs), args.init_pct, args.seed, split_cache_dir
    )
    step_budget = int(round(len(train_pairs) * args.step_pct))
    num_rounds = int(round((args.max_pct - args.init_pct) / args.step_pct)) + 1

    records = []
    history_indices = {}

    for r in range(num_rounds):
        t0 = time.time()
        pct = round(100.0 * len(labeled_idx) / len(train_pairs), 1)
        round_tag = f"R{r}_{pct:.0f}pct"
        print(f"\n========== {exp_name} | Round {r}/{num_rounds-1} | L={len(labeled_idx)} ({pct}%) | U={len(unlabeled_idx)} ==========")

        seed_everything(args.seed + r)
        model = UnifiedSegModel(args.arch, num_classes=num_classes, dropout=dropout_p).to(device)

        l_loader = DataLoader(
            Subset(ds_train_l, labeled_idx), batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True,
        )
        u_loader = DataLoader(
            Subset(ds_train_u, unlabeled_idx), batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True,
        ) if len(unlabeled_idx) >= args.batch_size else None

        metrics = train_round(args, model, l_loader, u_loader, val_loader, device, meta, palette, round_tag)
        elapsed_min = round((time.time() - t0) / 60.0, 2)

        row = {
            "round": r,
            "labeled_count": len(labeled_idx),
            "labeled_pct": pct,
            "time_min": elapsed_min,
            **metrics,
        }
        records.append(row)
        history_indices[round_tag] = list(labeled_idx)

        pd.DataFrame(records).to_csv(os.path.join(save_dir, "results.csv"), index=False)
        with open(os.path.join(save_dir, "selected_indices.json"), "w") as f:
            json.dump(history_indices, f)

        if r == num_rounds - 1:
            evaluate(model, val_loader, device, meta, palette, save_vis_dir=os.path.join(save_dir, f"vis_{int(round(pct))}pct"))
            torch.save(model.state_dict(), os.path.join(save_dir, f"best_{round_tag}.pt"))
            break

        cw = (
            compute_class_weights(train_pairs, labeled_idx, gamma=args.rare_gamma, num_classes=num_classes)
            if (args.method == "cals_pp" and not args.no_rare_weight)
            else None
        )
        chosen, unlabeled_idx = select_samples(
            method=args.method,
            model=model,
            eval_dataset=ds_pool_eval,
            labeled_indices=labeled_idx,
            unlabeled_indices=unlabeled_idx,
            budget=step_budget,
            batch_size=args.eval_batch_size,
            device=device,
            class_weights=cw,
            temperature=args.temperature,
            use_jsd=not args.no_jsd,
            use_rare_weight=not args.no_rare_weight,
            use_diversity=not args.no_diversity,
            cand_ratio=args.cand_ratio,
        )
        labeled_idx = sorted(labeled_idx + chosen)

    print(f"\n实验完成！结果已保存至: {os.path.join(save_dir, 'results.csv')}")


if __name__ == "__main__":
    main()