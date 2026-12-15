import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from transformers import SegformerForSemanticSegmentation


class UnifiedSegModel(nn.Module):
    """
    统一封装 SegFormer-B2 与 DeepLabV3+ (ResNet-50)。
    - 输出与输入同分辨率的 logits (B, C, H, W)
    - 可选返回编码器全局平均池化 (GAP) 特征向量，零额外开销支持 Core-set 与 CALS++ 多样性采样
    """

    def __init__(self, arch: str, num_classes: int = 19, dropout: float = 0.0):
        super().__init__()
        self.arch = arch.lower()
        self.num_classes = num_classes
        self._cached_feat = None

        if self.arch == "deeplabv3plus":
            self.net = smp.DeepLabV3Plus(
                encoder_name="resnet50",
                encoder_weights="imagenet",
                in_channels=3,
                classes=num_classes,
            )
            # 通过 Hook 抓取编码器最后一层特征，完全免疫 smp 版本差异
            self.net.encoder.register_forward_hook(self._save_encoder_feat)
            self.mc_drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        elif self.arch == "segformer":
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/mit-b2",
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
            self.mc_drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()
        else:
            raise ValueError(f"Unsupported arch: {arch}. Use 'segformer' or 'deeplabv3plus'.")

    def _save_encoder_feat(self, module, inputs, outputs):
        self._cached_feat = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs

    def forward(self, x: torch.Tensor, return_features: bool = False):
        h, w = x.shape[-2:]
        if self.arch == "deeplabv3plus":
            logits = self.net(x)
            feat = self._cached_feat
        else:
            outputs = self.net(pixel_values=x, output_hidden_states=return_features)
            logits = F.interpolate(
                outputs.logits, size=(h, w), mode="bilinear", align_corners=False
            )
            feat = outputs.hidden_states[-1] if return_features else None

        logits = self.mc_drop(logits)
        if return_features:
            gap = F.adaptive_avg_pool2d(feat.float(), 1).flatten(1)
            return logits, gap
        return logits

    def enable_mc_dropout(self):
        """用于 QBC (MC-Dropout) 基线：eval 模式下强制激活所有 Dropout 层"""
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    def build_optimizer(self, lr: float = None):
        """为解码头分配 10x 学习率（语义分割标准提分技巧）"""
        if self.arch == "segformer":
            base_lr = lr if lr is not None else 6e-5
            enc_params, dec_params = [], []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if "decode_head" in name:
                    dec_params.append(p)
                else:
                    enc_params.append(p)
            return torch.optim.AdamW(
                [
                    {"params": enc_params, "lr": base_lr},
                    {"params": dec_params, "lr": base_lr * 10.0},
                ],
                weight_decay=1e-2,
            )
        else:
            base_lr = lr if lr is not None else 1e-4
            enc_params, dec_params = [], []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if "encoder" in name:
                    enc_params.append(p)
                else:
                    dec_params.append(p)
            return torch.optim.AdamW(
                [
                    {"params": enc_params, "lr": base_lr},
                    {"params": dec_params, "lr": base_lr * 10.0},
                ],
                weight_decay=1e-4,
            )
