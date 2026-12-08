import os
import sys
import importlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from .dino_meta import get_dino_arch_spec, resolve_dino_arch, resolve_dino_fusion_layers


class DinoV3FeatureExtractor(nn.Module):

    def __init__(
        self,
        dino_arch="auto",
        weights_path="dinov3/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        fusion_layers=None,
        device="cuda",
    ):
        super().__init__()
        self.device = torch.device(device)
        repo_dir = os.environ.get("DDFLOOD_DINO_REPO", "")
        if not repo_dir or not (Path(repo_dir) / "hubconf.py").is_file():
            raise FileNotFoundError(
                "Provide --dino-repo pointing to the official DINOv3 checkout"
            )
        if not Path(weights_path).is_file():
            raise FileNotFoundError(
                f"DINOv3 weights not found: {weights_path}. Supply the official weights with --dino_weight."
            )
        self.dino_arch = resolve_dino_arch(dino_arch, weights_path)
        spec = get_dino_arch_spec(self.dino_arch)
        sys.path.insert(0, str(Path(repo_dir).resolve()))
        backbones = importlib.import_module("dinov3.hub.backbones")
        if (
            not Path(backbones.__file__)
            .resolve()
            .is_relative_to(Path(repo_dir).resolve())
        ):
            raise RuntimeError("A different DINOv3 package is already imported")
        self.model = getattr(backbones, self.dino_arch)(weights=weights_path)
        self.model = self.model.eval().to(self.device)
        self.embed_dim = int(spec["embed_dim"])
        self.patch_size = int(spec["patch_size"])
        self.fusion_layers = resolve_dino_fusion_layers(self.dino_arch, fusion_layers)
        for p in self.model.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    def extract_layers(
        self, x: torch.Tensor, layer_ids: list[int]
    ) -> list[torch.Tensor]:
        if not layer_ids:
            raise ValueError("layer_ids must not be empty")
        num_layers = int(get_dino_arch_spec(self.dino_arch)["num_layers"])
        invalid = [value for value in layer_ids if value < 0 or value >= num_layers]
        if invalid:
            raise ValueError(f"Invalid DINO diagnostic layers: {invalid}")
        scale_factor = 2 / (512 / x.shape[-1])
        x = F.interpolate(
            x, size=(512, 512), mode="bilinear", align_corners=False, antialias=True
        )
        with torch.no_grad():
            feats = self.model.get_intermediate_layers(
                x, n=layer_ids, reshape=True, norm=True
            )
            return [
                F.interpolate(
                    feat,
                    scale_factor=scale_factor,
                    mode="bilinear",
                    align_corners=False,
                )
                for feat in feats
            ]

    def forward(self, x):
        return self.extract_layers(x, self.fusion_layers)


class SeparableAdapterBlock(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, r: int = 64, act=nn.SiLU):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_dim, r, kernel_size=1, bias=False),
            nn.BatchNorm2d(r),
            act(inplace=True),
        )
        self.dw = nn.Sequential(
            nn.Conv2d(r, r, kernel_size=3, padding=1, groups=r, bias=False),
            nn.BatchNorm2d(r),
            act(inplace=True),
        )
        self.proj = nn.Conv2d(r, out_dim, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.reduce(x)
        x = self.dw(x)
        x = self.proj(x)
        return x


class DinoPyramidAdapter(nn.Module):

    def __init__(
        self, in_dim=1024, out_dim=256, bottleneck=64, share=False, num_levels=3
    ):
        super().__init__()
        self.num_levels = num_levels
        if share:
            self.blocks = nn.ModuleList(
                [SeparableAdapterBlock(in_dim, out_dim, r=bottleneck)]
            )
        else:
            self.blocks = nn.ModuleList(
                [
                    SeparableAdapterBlock(in_dim, out_dim, r=bottleneck)
                    for _ in range(num_levels)
                ]
            )
        self.share = share

    def forward(self, feats):
        if len(feats) != self.num_levels:
            raise ValueError(
                f"DinoPyramidAdapter expects {self.num_levels} features, got {len(feats)}"
            )
        outs = []
        for i, x in enumerate(feats):
            x = F.interpolate(
                x,
                scale_factor=1.0 / 2**i,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            block = self.blocks[0] if self.share else self.blocks[i]
            outs.append(block(x))
        return outs
