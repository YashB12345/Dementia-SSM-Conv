"""MedMamba + pretrained EfficientNet side branch ("Option B").

A pretrained EfficientNet runs on the full image next to MedMamba. Its feature
maps at strides 4/8/16/32 line up with MedMamba's four stages (56/28/14/7 at
224 px). Before each stage, the EfficientNet map is projected to that stage's
width and added to the Mamba tokens through a learnable gate that starts at 0,
so at step 0 the network behaves exactly like plain MedMamba and learns how
much EfficientNet to mix in. The classifier sees both pooled branches.

Usage:
    from MedMambaEffNet import MedMambaEffNet
    net = MedMambaEffNet(num_classes=4, effnet="efficientnet_b0", pretrained=True)
    optimizer = torch.optim.AdamW(net.param_groups(lr=1e-4, effnet_lr=1e-5))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.layers import trunc_normal_

from MedMamba import VSSM


class StageFusion(nn.Module):
    """Project an EfficientNet map (B,C_e,H,W) to MedMamba width and gate-add it
    to the tokens (B,H,W,C)."""

    def __init__(self, eff_ch: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(eff_ch, dim)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.zeros(dim))  # 0 => starts as plain MedMamba
        trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        if feat.shape[-2:] != tokens.shape[1:3]:  # input not a multiple of 32
            feat = F.interpolate(feat, size=tokens.shape[1:3], mode="bilinear", align_corners=False)
        if feat.requires_grad:
            # MPS: the permute below sends a non-contiguous gradient into the
            # EfficientNet conv backward, which raises "view size is not
            # compatible"; force it contiguous before it gets there.
            feat.register_hook(lambda g: g.contiguous())
        f = feat.permute(0, 2, 3, 1)
        return tokens + self.gate * self.norm(self.proj(f))


class MedMambaEffNet(VSSM):
    def __init__(self, effnet: str = "efficientnet_b0", pretrained: bool = True,
                 freeze_effnet: bool = False,
                 input_mean=(0.5, 0.5, 0.5), input_std=(0.5, 0.5, 0.5), **vssm_kwargs):
        """input_mean/input_std: the transforms.Normalize values the images were
        normalised with, so the EfficientNet branch can be fed the statistics its
        pretrained weights expect (pass the ImageNet values if you already use them)."""
        # VSSM.__init__ re-initialises every Conv2d/Linear it owns, so build it
        # first and add the pretrained EfficientNet afterwards.
        super().__init__(**vssm_kwargs)

        self.effnet = timm.create_model(effnet, pretrained=pretrained,
                                        features_only=True, out_indices=(1, 2, 3, 4))
        eff_chs = self.effnet.feature_info.channels()        # B0: [24, 40, 112, 320]
        reductions = self.effnet.feature_info.reduction()    # [4, 8, 16, 32]
        assert reductions == [4, 8, 16, 32], reductions
        assert len(self.dims) == 4, "expects MedMamba's 4 stages"

        self.fuse = nn.ModuleList(StageFusion(c, d) for c, d in zip(eff_chs, self.dims))

        # Classifier sees pooled Mamba features + pooled EfficientNet features.
        self.head = nn.Linear(self.num_features + eff_chs[-1], self.num_classes)
        trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        # Statistics the pretrained EfficientNet expects (ImageNet). Inputs arrive
        # normalised with input_mean/input_std; re-normalise them for the CNN.
        cfg = getattr(self.effnet, "pretrained_cfg", None) or getattr(self.effnet, "default_cfg", None) or {}
        mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
        std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
        self.register_buffer("eff_mean", mean, persistent=False)
        self.register_buffer("eff_std", std, persistent=False)
        self.register_buffer("in_mean", torch.tensor(input_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("in_std", torch.tensor(input_std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self._same_norm = bool(torch.allclose(self.in_mean, mean) and torch.allclose(self.in_std, std))

        if freeze_effnet:
            for p in self.effnet.parameters():
                p.requires_grad = False

    def _effnet_input(self, x: torch.Tensor) -> torch.Tensor:
        if self._same_norm:                       # already ImageNet-normalised
            return x
        x01 = x * self.in_std + self.in_mean      # undo the dataset's Normalize
        return (x01 - self.eff_mean) / self.eff_std

    def forward_backbone(self, x):
        feats = self.effnet(self._effnet_input(x))   # 4 maps, strides 4..32
        t = self.pos_drop(self.patch_embed(x))       # B, H/4, W/4, C0
        for layer, fuse, f in zip(self.layers, self.fuse, feats):
            t = fuse(t, f)       # inject EfficientNet at this stage's resolution
            t = layer(t)         # SS_Conv_SSM blocks, then patch merging
        return t, feats[-1]

    def forward(self, x):
        t, f_last = self.forward_backbone(x)
        pooled = torch.cat([t.mean(dim=(1, 2)), f_last.mean(dim=(2, 3))], dim=1)
        return self.head(pooled)

    def param_groups(self, lr: float = 1e-4, effnet_lr: float = 1e-5, weight_decay: float = 0.05):
        """Lower LR for the pretrained EfficientNet than for the new layers."""
        eff = [p for p in self.effnet.parameters() if p.requires_grad]
        eff_ids = {id(p) for p in self.effnet.parameters()}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in eff_ids]
        return [{"params": rest, "lr": lr, "weight_decay": weight_decay},
                {"params": eff, "lr": effnet_lr, "weight_decay": weight_decay}]


def medmamba_effnet_t(num_classes, **kw):
    return MedMambaEffNet(depths=[2, 2, 4, 2], dims=[96, 192, 384, 768], num_classes=num_classes, **kw)


def medmamba_effnet_s(num_classes, **kw):
    return MedMambaEffNet(depths=[2, 2, 8, 2], dims=[96, 192, 384, 768], num_classes=num_classes, **kw)
