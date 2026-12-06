"""EfficientNet-first hybrid: torchvision EfficientNet-B0 + a MedMamba side branch.

The EfficientNet part is exactly the model in efficientnet_7fold_cv.py: same
torchvision efficientnet_b0, same ImageNet weights, same classifier
(Dropout + Linear(1280, num_classes)). Its attribute names (features, avgpool,
classifier) are kept so the Grad-CAM code (target_layer = model.features[-1])
works unchanged.

MedMamba is added as a residual branch:

    image -> EfficientNet features[0..tap] -> features[tap+1..8] -> pool -> classifier -> logits_cnn
                                    |
                                    +-> Linear -> MedMamba SS-Conv-SSM stages -> pool -> head -> logits_mamba
    logits = logits_cnn + logits_mamba

The Mamba branch reads the mid-level EfficientNet map (by default features[5]:
112 channels at 14x14 = 196 tokens) and models long-range relations between
regions with the SS2D scans. Its output head is initialised to zero, so at the
start of training the hybrid computes exactly the same function and gradients as
the plain EfficientNet; the Mamba branch only changes the prediction as far as
training finds it helpful.
"""
import torch
import torch.nn as nn
from torchvision import models
from timm.models.layers import trunc_normal_

from MedMamba import VSSLayer, PatchMerging2D, _contig_grad


def _out_channels(block: nn.Module) -> int:
    convs = [m for m in block.modules() if isinstance(m, nn.Conv2d)]
    return convs[-1].out_channels


class MambaBranch(nn.Module):
    """Projection + MedMamba stages (SS-Conv-SSM blocks) on a B,H,W,C token map."""

    def __init__(self, in_ch, dims=(192, 384), depths=(2, 2), d_state=16, drop_path_rate=0.1):
        super().__init__()
        assert all(dims[i + 1] == 2 * dims[i] for i in range(len(dims) - 1)), \
            "PatchMerging2D doubles the width, so each dim must be 2x the previous"
        self.proj = nn.Linear(in_ch, dims[0])
        self.proj_norm = nn.LayerNorm(dims[0])
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            self.layers.append(VSSLayer(
                dim=dim, depth=depth, d_state=d_state,
                drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                norm_layer=nn.LayerNorm,
                downsample=PatchMerging2D if i < len(dims) - 1 else None,
            ))
        self.out_norm = nn.LayerNorm(dims[-1])
        self.out_dim = dims[-1]
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):  # same scheme as MedMamba's VSSM
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):                       # x: B,H,W,C_in
        t = self.proj_norm(self.proj(x))
        for layer in self.layers:
            t = layer(t)
        return self.out_norm(t).mean(dim=(1, 2))   # B, out_dim


class EffNetMedMamba(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, tap: int = 5,
                 mamba_dims=(192, 384), mamba_depths=(2, 2), d_state: int = 16,
                 drop_path_rate: float = 0.1, mamba_dropout: float = 0.2):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        in_features = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_features, num_classes)   # as in efficientnet_7fold_cv.py

        self.features = base.features       # same module names as torchvision's EfficientNet
        self.avgpool = base.avgpool
        self.classifier = base.classifier

        self.tap = tap
        self.mamba = MambaBranch(_out_channels(self.features[tap]), mamba_dims, mamba_depths,
                                 d_state, drop_path_rate)
        self.mamba_head = nn.Sequential(nn.Dropout(mamba_dropout),
                                        nn.Linear(self.mamba.out_dim, num_classes))
        # Zero-init: the Mamba branch contributes nothing until training moves it.
        nn.init.zeros_(self.mamba_head[1].weight)
        nn.init.zeros_(self.mamba_head[1].bias)

    def forward(self, x):
        tapped = None
        for i, block in enumerate(self.features):
            x = block(x)
            if i == self.tap:
                tapped = x
        logits = self.classifier(torch.flatten(self.avgpool(x), 1))

        # MPS: the permute below would send a non-contiguous gradient into the
        # EfficientNet conv backward; _contig_grad fixes that.
        tokens = _contig_grad(tapped).permute(0, 2, 3, 1)       # B,H,W,C
        return logits + self.mamba_head(self.mamba(tokens))

    def param_groups(self, effnet_lr: float = 1e-3, mamba_lr: float = 1e-4):
        """EfficientNet at the learning rate that works for it alone; Mamba branch lower."""
        mamba_params = list(self.mamba.parameters()) + list(self.mamba_head.parameters())
        mamba_ids = {id(p) for p in mamba_params}
        effnet_params = [p for p in self.parameters() if id(p) not in mamba_ids]
        return [{"params": effnet_params, "lr": effnet_lr},
                {"params": mamba_params, "lr": mamba_lr}]

    def mamba_head_norm(self) -> float:
        """How far the Mamba branch has moved from 0 (0 = plain EfficientNet)."""
        return self.mamba_head[1].weight.norm().item()
