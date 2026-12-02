"""Original and gated DpSSeg models and the three comparison baselines."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SCSE(nn.Module):
    """Spatial and channel squeeze-and-excitation (Roy et al., 2018)."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.cse = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
        )
        self.sse = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, k=3):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class Encoder(nn.Module):
    def __init__(self, pretrained=True, use_scse=True):
        super().__init__()
        try:
            base = models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        except TypeError:
            base = models.resnet34(pretrained=pretrained)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        self.scse = (nn.ModuleList([SCSE(c) for c in (64, 128, 256, 512)])
                     if use_scse else None)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            feats.append(x)
        if self.scse is not None:
            feats = [m(f) for m, f in zip(self.scse, feats)]
        return feats  # 1/4, 1/8, 1/16, 1/32


class DecoderBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBN(cin + (cskip or 0), cout),
            ConvBN(cout, cout),
        )

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear",
                                     align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class PyramidContext(nn.Module):
    """Residual regional pooling with an initially neutral projection."""

    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(size), nn.Conv2d(channels, 32, 1), nn.ReLU())
            for size in (1, 2, 3, 6)
        ])
        self.project = nn.Conv2d(128, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)
        self.gate = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        regions = [F.interpolate(branch(x), size=x.shape[-2:], mode="bilinear",
                                 align_corners=False) for branch in self.branches]
        residual = self.project(torch.cat(regions, dim=1))
        return x + residual * torch.sigmoid(self.gate(x))


class DpSSeg(nn.Module):
    """Fuse four decoder stages or use the final stage alone in the fusion ablation."""

    def __init__(self, num_classes=2, pretrained=True, use_scse=True,
                 use_fusion=True, use_aux=True, gated_context=False):
        super().__init__()
        self.encoder = Encoder(pretrained=pretrained, use_scse=use_scse)
        self.use_fusion = use_fusion
        self.use_aux = use_aux

        c4, c2, fused = 256, 256, 256
        self.dec16 = DecoderBlock(512, 256, 256)
        self.dec8 = DecoderBlock(256, 128, 256)
        self.dec4 = DecoderBlock(256, 64, c4)
        self.dec2 = DecoderBlock(c4, 0, c2)

        self.fuse = nn.Sequential(
            ConvBN(512 + c4 + c2, fused, k=1),
            ConvBN(fused, fused),
        )
        self.main_head = nn.Conv2d(fused if use_fusion else c2, num_classes, 1)
        self.aux_heads = nn.ModuleList(
            [nn.Conv2d(width, num_classes, 1) for width in (256, 256, c4, c2)])
        self.context = PyramidContext(512) if gated_context else None

    def forward(self, x):
        f1, f2, f3, f4 = self.encoder(x)
        if self.context is not None:
            f4 = self.context(f4)
        d16 = self.dec16(f4, f3)   # 1/16
        d8 = self.dec8(d16, f2)    # 1/8
        d4 = self.dec4(d8, f1)     # 1/4
        d2 = self.dec2(d4, None)   # 1/2
        stages = [d16, d8, d4, d2]

        if self.use_fusion:
            h, w = d4.shape[-2:]
            cat = torch.cat(
                [F.interpolate(s, size=(h, w), mode="bilinear", align_corners=False)
                 for s in stages], dim=1)
            feat = self.fuse(cat)
        else:
            feat = d2

        main = self.main_head(feat)
        main = F.interpolate(main, size=x.shape[-2:], mode="bilinear",
                             align_corners=False)

        aux = []
        if self.use_aux:
            for head, s in zip(self.aux_heads, stages):
                a = head(s)
                aux.append(F.interpolate(a, size=x.shape[-2:], mode="bilinear",
                                         align_corners=False))
        return main, aux


def build_model(cfg):
    if any(cfg.get(key, False) for key in ("detail_fusion", "pyramid_context", "slim_decoder")):
        raise ValueError("Checkpoint uses an architecture outside the released experiment protocol.")
    return DpSSeg(num_classes=2,
                  pretrained=cfg.get("pretrained", True),
                  use_scse=cfg.get("scse", True),
                  use_fusion=cfg.get("fusion", True),
                  use_aux=cfg.get("aux", True),
                  gated_context=cfg.get("gated_context", False))


def build_smp(arch, encoder="resnet34", pretrained=True):
    """Build a comparison model with the same encoder family as DpSSeg."""
    import segmentation_models_pytorch as smp

    cls = {"unet": smp.Unet, "pspnet": smp.PSPNet,
           "deeplabv3plus": smp.DeepLabV3Plus}[arch]
    return cls(encoder_name=encoder,
               encoder_weights="imagenet" if pretrained else None,
               in_channels=3, classes=2)


def build_from_ckpt(ck):
    """Restore the architecture recorded in a checkpoint."""
    cfg = ck.get("cfg", {})
    if cfg.get("arch") in (None, "dpseg"):
        return build_model(cfg)
    return build_smp(cfg["arch"], cfg.get("encoder", "resnet34"),
                     pretrained=False)
