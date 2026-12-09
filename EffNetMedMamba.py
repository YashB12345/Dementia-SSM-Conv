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

    def embed(self, x):                         # x: B,H,W,C_in -> B,H,W,dims[0]
        return self.proj_norm(self.proj(x))

    def pool(self, t):                          # t: B,H,W,dims[-1] -> B,out_dim
        return self.out_norm(t).mean(dim=(1, 2))

    def forward(self, x):                       # x: B,H,W,C_in
        t = self.embed(x)
        for layer in self.layers:
            t = layer(t)
        return self.pool(t)


class GatedInject(nn.Module):
    """Add Mamba tokens (B,H,W,D) into an EfficientNet map (B,C,H,W) through a
    per-channel gate that starts at 0, so the EfficientNet path is unchanged at
    initialisation. The projection is randomly initialised (not zero): with both
    at zero the gate would receive no gradient and never open."""

    def __init__(self, mamba_dim: int, eff_ch: int):
        super().__init__()
        self.norm = nn.LayerNorm(mamba_dim)
        self.proj = nn.Linear(mamba_dim, eff_ch)
        self.gate = nn.Parameter(torch.zeros(eff_ch))
        trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, eff_map, tokens):
        if eff_map.shape[-2:] != tokens.shape[1:3]:
            raise ValueError(f"feedback shape mismatch: EfficientNet {tuple(eff_map.shape)} "
                             f"vs Mamba tokens {tuple(tokens.shape)}")
        inj = self.proj(self.norm(tokens)).permute(0, 3, 1, 2)
        return eff_map + self.gate.view(1, -1, 1, 1) * inj


class EffNetMedMamba(nn.Module):
    """feedback=False (default): the original model. Mamba reads features[tap] and
    only its logits are added at the end (state_dict unchanged from before).

    feedback=True: Mamba also writes back into EfficientNet. Stage-1 tokens
    (14x14, before patch merging) are gate-added to the output of features[tap];
    stage-2 tokens (7x7) are gate-added to the output of features[feedback_tap2],
    just before the final 1x1 conv. Both gates start at 0, so training starts
    from exactly the plain EfficientNet + zero Mamba head.
    """

    def __init__(self, num_classes: int, pretrained: bool = True, tap: int = 5,
                 mamba_dims=(192, 384), mamba_depths=(2, 2), d_state: int = 16,
                 drop_path_rate: float = 0.1, mamba_dropout: float = 0.2,
                 feedback: bool = False, feedback_tap2: int = 7):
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

        self.feedback = feedback
        if feedback:
            assert len(mamba_dims) == 2, "feedback expects two Mamba stages"
            assert tap < feedback_tap2 < len(self.features) - 1, \
                "feedback_tap2 must come after tap and before the final 1x1 conv"
            self.feedback_tap2 = feedback_tap2
            self.inject = nn.ModuleList([
                GatedInject(mamba_dims[0], _out_channels(self.features[tap])),
                GatedInject(mamba_dims[1], _out_channels(self.features[feedback_tap2])),
            ])

    def _forward_feedback(self, x, use_feedback: bool = True):
        stage1, stage2 = self.mamba.layers
        t = None
        for i, block in enumerate(self.features):
            x = block(x)
            if i == self.tap:
                # MPS: see _contig_grad note in forward_parts.
                t = self.mamba.embed(_contig_grad(x).permute(0, 2, 3, 1))
                for blk in stage1.blocks:
                    t = blk(t)                    # 14x14 tokens, before patch merging
                if use_feedback:
                    x = self.inject[0](x, t)      # Mamba stage 1 -> EfficientNet
                t = stage2(stage1.downsample(t))  # 7x7 tokens
            elif i == self.feedback_tap2 and use_feedback:
                x = self.inject[1](x, t)          # Mamba stage 2 -> EfficientNet
        logits_effnet = self.classifier(torch.flatten(self.avgpool(x), 1))
        logits_mamba = self.mamba_head(self.mamba.pool(t))
        return logits_effnet, logits_mamba

    def forward_parts(self, x, use_feedback: bool = True):
        """Return (logits_effnet, logits_mamba) separately; forward() is their sum.

        With feedback=True the EfficientNet logits already include Mamba's
        injected features; use_feedback=False closes the gates for this call
        (an ablation: the same trained weights without the feedback paths)."""
        if self.feedback:
            return self._forward_feedback(x, use_feedback)
        tapped = None
        for i, block in enumerate(self.features):
            x = block(x)
            if i == self.tap:
                tapped = x
        logits_effnet = self.classifier(torch.flatten(self.avgpool(x), 1))

        # MPS: the permute below would send a non-contiguous gradient into the
        # EfficientNet conv backward; _contig_grad fixes that.
        tokens = _contig_grad(tapped).permute(0, 2, 3, 1)       # B,H,W,C
        logits_mamba = self.mamba_head(self.mamba(tokens))
        return logits_effnet, logits_mamba

    def forward(self, x):
        logits_effnet, logits_mamba = self.forward_parts(x)
        return logits_effnet + logits_mamba

    def param_groups(self, effnet_lr: float = 1e-3, mamba_lr: float = 1e-4):
        """EfficientNet at the learning rate that works for it alone; Mamba branch lower."""
        mamba_params = list(self.mamba.parameters()) + list(self.mamba_head.parameters())
        if self.feedback:
            mamba_params += list(self.inject.parameters())   # new layers: Mamba LR
        mamba_ids = {id(p) for p in mamba_params}
        effnet_params = [p for p in self.parameters() if id(p) not in mamba_ids]
        return [{"params": effnet_params, "lr": effnet_lr},
                {"params": mamba_params, "lr": mamba_lr}]

    def mamba_head_norm(self) -> float:
        """How far the Mamba branch has moved from 0 (0 = plain EfficientNet)."""
        return self.mamba_head[1].weight.norm().item()

    def feedback_gate_means(self):
        """Mean |gate| of each feedback path (0 = closed). Empty without feedback."""
        if not self.feedback:
            return []
        return [inj.gate.abs().mean().item() for inj in self.inject]


@torch.no_grad()
def branch_report(model: EffNetMedMamba, loader, device) -> dict:
    """Accuracy of each branch's logits alone and of their sum, plus how much the
    Mamba branch changes the hybrid's predictions.

    The single-branch accuracies are diagnostics only: the two heads are trained to
    work as a sum, so neither is a standalone classifier once Mamba has moved.
    With feedback=True, "EfficientNet only" already contains Mamba's injected
    features; "acc_sum_no_feedback" re-runs the same weights with the feedback
    gates closed, to show what the feedback paths add.
    """
    model.eval()
    eff_all, mamba_all, labels_all, nofb_all = [], [], [], []
    for images, labels in loader:
        images = images.to(device)
        l_eff, l_mamba = model.forward_parts(images)
        eff_all.append(l_eff.float().cpu())
        mamba_all.append(l_mamba.float().cpu())
        labels_all.append(labels)
        if model.feedback:
            a, b = model.forward_parts(images, use_feedback=False)
            nofb_all.append((a + b).float().cpu())
    l_eff, l_mamba, y = torch.cat(eff_all), torch.cat(mamba_all), torch.cat(labels_all)
    l_sum = l_eff + l_mamba
    extra = {}
    if model.feedback:
        extra = {"acc_sum_no_feedback": (torch.cat(nofb_all).argmax(1) == y).float().mean().item(),
                 "gate_means": model.feedback_gate_means()}

    p_eff, p_mamba, p_sum = l_eff.argmax(1), l_mamba.argmax(1), l_sum.argmax(1)
    eff_ok, sum_ok = p_eff == y, p_sum == y

    def spread(l):  # mean |logit| after removing each row's mean (a shift doesn't change softmax)
        return (l - l.mean(1, keepdim=True)).abs().mean().item()

    return {
        "n": len(y),
        "acc_sum": sum_ok.float().mean().item(),
        "acc_effnet": eff_ok.float().mean().item(),
        "acc_mamba": (p_mamba == y).float().mean().item(),
        "logit_spread_effnet": spread(l_eff),
        "logit_spread_mamba": spread(l_mamba),
        "changed": (p_sum != p_eff).sum().item(),       # predictions Mamba flipped
        "fixed": (~eff_ok & sum_ok).sum().item(),       # EfficientNet wrong -> hybrid right
        "broken": (eff_ok & ~sum_ok).sum().item(),      # EfficientNet right -> hybrid wrong
        **extra,
    }


def format_branch_report(r: dict) -> str:
    s = (f"  sum (hybrid):      {r['acc_sum']:.4f}\n"
         f"  EfficientNet only: {r['acc_effnet']:.4f}   logit spread {r['logit_spread_effnet']:.3f}\n"
         f"  Mamba only:        {r['acc_mamba']:.4f}   logit spread {r['logit_spread_mamba']:.3f}\n"
         f"  Mamba changed {r['changed']}/{r['n']} predictions: "
         f"{r['fixed']} fixed, {r['broken']} broken (net {r['fixed'] - r['broken']:+d})")
    if "acc_sum_no_feedback" in r:
        s += (f"\n  sum, feedback gates closed: {r['acc_sum_no_feedback']:.4f}   "
              f"gate |mean| stage1 {r['gate_means'][0]:.4f}, stage2 {r['gate_means'][1]:.4f}")
    return s
