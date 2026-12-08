import argparse
import json
import math
from pathlib import Path
from typing import List
import torch
from data.runtime_snapshot import resolve_auto_channel_stats
from model.backbones import DEFAULT_BACKBONE_NAME, DEFAULT_BACKBONE_WEIGHT
from model.modules.dino_meta import (
    DINO_ARCH_CHOICES,
    resolve_dino_arch,
    resolve_dino_fusion_layers,
)

OPTICAL_MEAN = [0.43, 0.411, 0.296]
OPTICAL_STD = [0.213, 0.156, 0.143]
PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
DEFAULT_DATA_ROOT = ""
DEFAULT_DATASET = "dataset"
DEFAULT_STATS_FILE = ""
DEFAULT_DINO_WEIGHT = "dinov3/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"


def _resolve_repo_relative_path(path_str: str) -> str:
    return str(Path(path_str).expanduser().resolve()) if path_str else ""


def _resolve_existing_project_path(path_str: str) -> str:
    return _resolve_repo_relative_path(path_str)


def _resolve_project_output_path(path_str: str) -> str:
    return _resolve_repo_relative_path(path_str)


def configure_external_sources(opt):
    import os

    repo = Path(opt.dino_repo).expanduser().resolve()
    if not (repo / "hubconf.py").is_file():
        raise FileNotFoundError(f"DINOv3 source must contain hubconf.py: {repo}")
    opt.dino_repo = str(repo)
    os.environ["DDFLOOD_DINO_REPO"] = str(repo)
    for name in ("dino_weight", "backbone_weight"):
        path = Path(getattr(opt, name)).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"--{name} not found: {path}")
        setattr(opt, name, str(path))


def prepare_inference_stats(opt, explicit):
    opt.stats_mode = "file"
    if "stats_file" in explicit and (not {"mean", "std"} & explicit):
        opt.mean = opt.std = None
    elif not {"mean", "std"} & explicit and (opt.mean is None or opt.std is None):
        raise ValueError(
            "Checkpoint has no normalization; provide --stats_file or --mean and --std"
        )
    if ("mean" in explicit) != ("std" in explicit):
        raise ValueError("--mean and --std must be supplied together")


def _parse_float_list(values: List[str] | None, field_name: str) -> List[float] | None:
    if values is None:
        return None
    if len(values) != 3:
        raise ValueError(f"{field_name} expects exactly 3 floats, got {len(values)}")
    return [float(v) for v in values]


def _validate_backbone_weight_path(path_str: str) -> None:
    suffixes = {s.lower() for s in Path(path_str).suffixes}
    if not suffixes:
        raise ValueError(
            "--backbone_weight must point to a local PyTorch weight file (.pth/.pt), got path without suffix."
        )
    if suffixes & {".tar", ".gz", ".zip", ".ckpt", ".index"}:
        raise ValueError(
            "--backbone_weight must be a local PyTorch .pth/.pt file. TensorFlow/TPU checkpoints must be converted first."
        )
    if not (".pth" in suffixes or ".pt" in suffixes):
        raise ValueError(
            f"--backbone_weight must be a local PyTorch .pth/.pt file, got: {path_str}"
        )


def _load_stats_from_json(stats_path: Path) -> tuple[List[float], List[float]]:
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    stats = payload.get("recommended_config_fields", payload)
    return _load_stats_values(stats, stats_path)


def resolve_norm_stats(opt) -> tuple[List[float], List[float]]:
    mean = _parse_float_list(opt.mean, "mean")
    std = _parse_float_list(opt.std, "std")
    if mean is not None or std is not None:
        if mean is None or std is None:
            raise ValueError("mean/std must be provided together")
        if any((not math.isfinite(value) for value in mean + std)):
            raise ValueError("mean/std must contain finite values")
        if any((value <= 0.0 for value in std)):
            raise ValueError("std must contain positive values")
        opt.stats_source = "explicit"
        opt.runtime_data_snapshot = None
        return (mean, std)
    stats_mode = str(getattr(opt, "stats_mode", "file")).lower()
    if stats_mode == "auto":
        dataset_root = Path(opt.dataroot) / str(opt.dataset)
        cache_dir = Path(opt.checkpoint_dir) / ".runtime_stats_cache"
        stats, snapshot, cache_path, cache_hit = resolve_auto_channel_stats(
            dataset_root, cache_dir
        )
        opt.runtime_data_snapshot = snapshot
        opt.stats_file = str(cache_path)
        opt.stats_source = "auto_cache" if cache_hit else "auto_computed"
        print(
            f"[INFO] runtime data snapshot={snapshot['runtime_snapshot_id'][:12]} | train={snapshot['splits']['train']['samples']} | val={snapshot['splits']['val']['samples']} | stats={opt.stats_source}"
        )
        recommended = stats.get("recommended_config_fields", stats)
        return _load_stats_values(recommended, cache_path)
    if opt.stats_file:
        opt.stats_source = "file"
        opt.runtime_data_snapshot = None
        return _load_stats_from_json(Path(opt.stats_file))
    dataset_name = str(opt.dataset)
    if dataset_name.startswith("S1GFloods"):
        candidate_dirs = [
            Path(opt.dataroot) / dataset_name,
            Path(opt.dataroot) / "S1GFloods_CD",
        ]
        for dataset_dir in candidate_dirs:
            default_stats = dataset_dir / "channel_stats_s1gfloods_train.json"
            if default_stats.exists():
                opt.stats_source = "discovered_file"
                opt.runtime_data_snapshot = None
                return _load_stats_from_json(default_stats)
        opt.stats_source = "sar_fallback"
        opt.runtime_data_snapshot = None
        return ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    opt.stats_source = "optical_default"
    opt.runtime_data_snapshot = None
    return (OPTICAL_MEAN.copy(), OPTICAL_STD.copy())


def _load_stats_values(stats: dict, source: Path) -> tuple[List[float], List[float]]:
    mean = stats.get("mean")
    std = stats.get("std")
    if mean is None or std is None:
        raise ValueError(f"Stats file missing mean/std: {source}")
    mean_values = _parse_float_list([str(v) for v in mean], "mean")
    std_values = _parse_float_list([str(v) for v in std], "std")
    if any((not math.isfinite(value) for value in mean_values + std_values)):
        raise ValueError(f"Stats mean/std must be finite: {source}")
    if any((value <= 0.0 for value in std_values)):
        raise ValueError(f"Stats std must be positive: {source}")
    return (mean_values, std_values)


def validate_stats_provenance(opt) -> None:
    if (
        str(getattr(opt, "stats_mode", "file")) != "file"
        or str(getattr(opt, "stats_source", "file")) != "file"
        or (not opt.stats_file)
    ):
        return
    stats_path = Path(opt.stats_file)
    if not stats_path.is_file():
        raise FileNotFoundError(f"Stats file not found: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats_split = stats.get("split")
    if stats_split != "train":
        raise ValueError(
            f"HarmoSSM normalization stats must use train split, got: {stats_split}"
        )


class Options:

    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def init(self):
        self.parser.add_argument(
            "--dino-repo",
            required=True,
            help="Official DINOv3 source directory.",
        )
        self.parser.set_defaults(
            backbone=DEFAULT_BACKBONE_NAME, dino_input_norm="imagenet"
        )
        self.parser.add_argument(
            "--gpu_ids", type=str, default="0", help="GPU IDs; -1 for CPU."
        )
        self.parser.add_argument("--name", type=str, default="HarmoSSM")
        self.parser.add_argument("--dataroot", type=str, default=DEFAULT_DATA_ROOT)
        self.parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
        self.parser.add_argument(
            "--dataset_mode",
            type=str,
            default="sar",
            choices=["auto", "default", "sar"],
            help="Augmentation mode; auto uses the dataset name.",
        )
        self.parser.add_argument(
            "--checkpoint_dir",
            type=str,
            default="./checkpoints",
            help="Model output directory.",
        )
        self.parser.add_argument(
            "--checkpoint",
            type=str,
            default="",
            help="Trained checkpoint v2.",
        )
        self.parser.add_argument(
            "--threshold",
            type=float,
            default=None,
            help="Prediction threshold; defaults to checkpoint selection.",
        )
        self.parser.add_argument("--save_test", action="store_true")
        self.parser.add_argument("--phase", type=str, default="train")
        self.parser.add_argument(
            "--backbone_weight",
            type=str,
            help="EfficientNet-B2 PyTorch weights (.pth/.pt).",
            required=True,
        )
        self.parser.add_argument(
            "--dino_arch",
            type=str,
            default="auto",
            choices=DINO_ARCH_CHOICES,
            help="DINOv3 architecture; auto uses the weight filename.",
        )
        self.parser.add_argument(
            "--dino_weight",
            type=str,
            help="DINOv3 weight file.",
            required=True,
        )
        self.parser.add_argument("--fpn_channels", type=int, default=128)
        self.parser.add_argument("--deform_groups", type=int, default=4)
        self.parser.add_argument("--gamma_mode", type=str, default="SE")
        self.parser.add_argument("--beta_mode", type=str, default="contextgatedconv")
        self.parser.add_argument(
            "--disable_soft_alignment",
            action="store_true",
            help="Disable soft alignment.",
        )
        self.parser.add_argument(
            "--align_window",
            type=int,
            default=5,
            help="Odd alignment window size.",
        )
        self.parser.add_argument(
            "--align_points",
            type=int,
            default=9,
            help="Sampling points per query.",
        )
        self.parser.add_argument(
            "--align_heads",
            type=int,
            default=4,
            help="Alignment attention heads.",
        )
        self.parser.add_argument(
            "--align_on_levels",
            nargs="+",
            type=int,
            default=[1, 2, 3],
            help="Alignment levels (1, 2, 3).",
        )
        self.parser.add_argument(
            "--align_qkv_bias",
            action="store_true",
            help="Enable query/key/value bias.",
        )
        self.parser.add_argument(
            "--align_offset_groups",
            type=int,
            default=4,
            help="Offset convolution groups.",
        )
        self.parser.add_argument(
            "--num_change_queries",
            type=int,
            default=16,
            help="Change queries per scale.",
        )
        self.parser.add_argument(
            "--cqi_heads",
            type=int,
            default=4,
            help="CQI attention heads.",
        )
        self.parser.add_argument(
            "--dino_fusion_layers",
            nargs="+",
            type=int,
            default=None,
            help="Three DINOv3 fusion layer indices.",
        )
        self.parser.add_argument(
            "--focal_class_weights",
            nargs=2,
            type=float,
            default=[0.25, 0.75],
            metavar=("BACKGROUND", "FOREGROUND"),
            help="Background and foreground loss weights.",
        )
        self.parser.add_argument(
            "--gamma", type=float, default=2.0, help="Focal loss gamma."
        )
        self.parser.add_argument("--batch_size", type=int, default=12)
        self.parser.add_argument("--num_epochs", type=int, default=80)
        self.parser.add_argument(
            "--input_size", type=int, default=256, help="Input size in pixels."
        )
        self.parser.add_argument(
            "--num_workers", type=int, default=8, help="Data loading workers."
        )
        self.parser.add_argument(
            "--radiometric_jitter_mode",
            type=str,
            default="shared",
            choices=["shared", "independent"],
            help="Shared or independent SAR intensity augmentation.",
        )
        self.parser.add_argument("--lr", type=float, default=0.0001)
        self.parser.add_argument("--weight_decay", type=float, default=0.0005)
        self.parser.add_argument(
            "--head_lr_mult",
            type=float,
            default=2.0,
            help="Learning-rate multiplier for new modules.",
        )
        self.parser.add_argument(
            "--aux_loss_weight",
            type=float,
            default=1.0,
            help="Initial auxiliary loss weight.",
        )
        self.parser.add_argument(
            "--aux_loss_weight_end",
            type=float,
            default=0.5,
            help="Final auxiliary loss weight.",
        )
        self.parser.add_argument(
            "--aux_decay_start_epoch",
            type=int,
            default=5,
            help="Auxiliary loss decay start epoch.",
        )
        self.parser.add_argument(
            "--tversky_beta_start",
            type=float,
            default=0.7,
            help="Initial Tversky false-negative weight.",
        )
        self.parser.add_argument(
            "--tversky_beta_end",
            type=float,
            default=0.55,
            help="Final Tversky false-negative weight.",
        )
        self.parser.add_argument(
            "--loss_anneal_epochs",
            type=int,
            default=20,
            help="Loss annealing duration in epochs.",
        )
        self.parser.add_argument(
            "--support_consistency_weight",
            type=float,
            default=0.03,
            help="Maximum support-consistency weight.",
        )
        self.parser.add_argument(
            "--coarse_consistency_weight",
            type=float,
            default=0.02,
            help="Maximum coarse-consistency weight.",
        )
        self.parser.add_argument(
            "--consistency_warmup_epochs",
            type=int,
            default=5,
            help="Consistency loss warmup epochs.",
        )
        self.parser.add_argument(
            "--consistency_ramp_epochs",
            type=int,
            default=10,
            help="Consistency loss ramp epochs.",
        )
        self.parser.add_argument(
            "--amp",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable CUDA mixed precision.",
        )
        self.parser.add_argument(
            "--amp_dtype",
            type=str,
            default="bf16",
            choices=["fp16", "bf16"],
            help="Mixed-precision dtype.",
        )
        self.parser.add_argument(
            "--grad_scaler_init_scale",
            type=float,
            default=4096.0,
            help="Initial FP16 gradient scale.",
        )
        self.parser.add_argument(
            "--seed", type=int, default=1, help="Random seed."
        )
        self.parser.add_argument(
            "--deterministic",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable deterministic settings.",
        )
        self.parser.add_argument(
            "--max_train_steps",
            type=int,
            default=-1,
            help="Training steps per epoch; -1 for all.",
        )
        self.parser.add_argument(
            "--max_val_steps",
            type=int,
            default=-1,
            help="Validation steps per epoch; -1 for all.",
        )
        self.parser.add_argument(
            "--stats_mode",
            type=str,
            default="auto",
            choices=["auto", "file"],
            help="auto: compute training statistics; file: use --stats_file.",
        )
        self.parser.add_argument(
            "--stats_file",
            type=str,
            default=DEFAULT_STATS_FILE,
            help="Training normalization JSON.",
        )
        self.parser.add_argument(
            "--mean",
            nargs="+",
            default=None,
            help="Three channel means; overrides the statistics file.",
        )
        self.parser.add_argument(
            "--std",
            nargs="+",
            default=None,
            help="Three channel standard deviations; overrides the statistics file.",
        )
        self.parser.add_argument(
            "--tiny_area_thresh",
            type=int,
            default=100,
            help="Tiny flood component area threshold.",
        )
        self.parser.add_argument(
            "--small_area_thresh",
            type=int,
            default=400,
            help="Small flood component area threshold.",
        )
        self.parser.add_argument(
            "--eval_fg_threshold",
            type=float,
            default=0.4,
            help="Diagnostic validation threshold only.",
        )
        self.parser.add_argument(
            "--threshold_min", type=float, default=0.05, help="Minimum validation threshold."
        )
        self.parser.add_argument(
            "--threshold_max", type=float, default=0.95, help="Maximum validation threshold."
        )
        self.parser.add_argument(
            "--threshold_step",
            type=float,
            default=0.01,
            help="Validation threshold step.",
        )

    def parse(self):
        self.init()
        return self.prepare(self.parser.parse_args())

    def prepare(self, opt):
        self.opt = opt
        configure_external_sources(opt)
        if not opt.dataroot:
            raise ValueError("--dataroot is required for training and evaluation")
        if self.opt.dataset_mode == "auto":
            if str(self.opt.dataset).startswith("S1GFloods"):
                self.opt.dataset_mode = "sar"
            else:
                self.opt.dataset_mode = "default"
        str_ids = self.opt.gpu_ids.split(",")
        self.opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                self.opt.gpu_ids.append(id)
        if len(self.opt.gpu_ids) > 0 and torch.cuda.is_available():
            torch.cuda.set_device(self.opt.gpu_ids[0])
        self.opt.dataroot = _resolve_existing_project_path(self.opt.dataroot)
        if self.opt.stats_file:
            self.opt.stats_file = _resolve_existing_project_path(self.opt.stats_file)
        self.opt.checkpoint_dir = _resolve_project_output_path(self.opt.checkpoint_dir)
        if self.opt.checkpoint:
            self.opt.checkpoint = _resolve_existing_project_path(self.opt.checkpoint)
        self.opt.dino_weight = _resolve_repo_relative_path(self.opt.dino_weight)
        if self.opt.backbone_weight:
            _validate_backbone_weight_path(self.opt.backbone_weight)
            self.opt.backbone_weight = _resolve_repo_relative_path(
                self.opt.backbone_weight
            )
        self.opt.dino_arch = resolve_dino_arch(self.opt.dino_arch, self.opt.dino_weight)
        self.opt.dino_fusion_layers = resolve_dino_fusion_layers(
            self.opt.dino_arch, self.opt.dino_fusion_layers
        )
        if self.opt.disable_soft_alignment:
            self.opt.align_on_levels = []
        else:
            self.opt.align_on_levels = sorted(
                {int(v) for v in self.opt.align_on_levels}
            )
            invalid_align_levels = [
                v for v in self.opt.align_on_levels if v not in {1, 2, 3}
            ]
            if invalid_align_levels:
                raise ValueError(
                    f"--align_on_levels only supports P1/P2/P3, got {invalid_align_levels}"
                )
        if self.opt.num_change_queries < 1:
            raise ValueError("--num_change_queries must be a positive integer")
        if self.opt.cqi_heads < 1:
            raise ValueError("--cqi_heads must be a positive integer")
        if self.opt.fpn_channels != 128:
            raise ValueError("HarmoSSM OSCD v1 requires --fpn_channels 128")
        if self.opt.head_lr_mult <= 0.0:
            raise ValueError("--head_lr_mult must be positive")
        focal_weights = [float(value) for value in self.opt.focal_class_weights]
        if any((value < 0.0 for value in focal_weights)) or sum(focal_weights) <= 0.0:
            raise ValueError(
                "--focal_class_weights must be non-negative with a positive sum"
            )
        focal_weight_sum = sum(focal_weights)
        self.opt.focal_class_weights = [
            value / focal_weight_sum for value in focal_weights
        ]
        if self.opt.aux_loss_weight < 0.0:
            raise ValueError("--aux_loss_weight must be non-negative")
        if self.opt.aux_loss_weight_end < 0.0:
            raise ValueError("--aux_loss_weight_end must be non-negative")
        if self.opt.aux_decay_start_epoch < 1:
            raise ValueError("--aux_decay_start_epoch must be >= 1")
        if not 0.0 <= self.opt.tversky_beta_start <= 1.0:
            raise ValueError("--tversky_beta_start must be within [0, 1]")
        if not 0.0 <= self.opt.tversky_beta_end <= 1.0:
            raise ValueError("--tversky_beta_end must be within [0, 1]")
        if self.opt.loss_anneal_epochs < 1:
            raise ValueError("--loss_anneal_epochs must be >= 1")
        if self.opt.support_consistency_weight < 0.0:
            raise ValueError("--support_consistency_weight must be non-negative")
        if self.opt.coarse_consistency_weight < 0.0:
            raise ValueError("--coarse_consistency_weight must be non-negative")
        if self.opt.consistency_warmup_epochs < 0:
            raise ValueError("--consistency_warmup_epochs must be >= 0")
        if self.opt.consistency_ramp_epochs < 1:
            raise ValueError("--consistency_ramp_epochs must be >= 1")
        if self.opt.grad_scaler_init_scale <= 0.0:
            raise ValueError("--grad_scaler_init_scale must be positive")
        if not 0.0 <= self.opt.eval_fg_threshold <= 1.0:
            raise ValueError("--eval_fg_threshold must be within [0, 1]")
        if not 0.0 <= self.opt.threshold_min <= self.opt.threshold_max <= 1.0:
            raise ValueError("threshold range must satisfy 0 <= min <= max <= 1")
        if self.opt.threshold_step <= 0.0:
            raise ValueError("--threshold_step must be positive")
        if self.opt.max_train_steps == 0 or self.opt.max_train_steps < -1:
            raise ValueError("--max_train_steps must be -1 or positive")
        if self.opt.max_val_steps == 0 or self.opt.max_val_steps < -1:
            raise ValueError("--max_val_steps must be -1 or positive")
        if self.opt.checkpoint and (not Path(self.opt.checkpoint).is_file()):
            raise FileNotFoundError(f"Checkpoint not found: {self.opt.checkpoint}")
        if self.opt.threshold is not None and (not 0.0 <= self.opt.threshold <= 1.0):
            raise ValueError("--threshold must be within [0, 1]")
        if self.opt.small_area_thresh < self.opt.tiny_area_thresh:
            raise ValueError("--small_area_thresh must be >= --tiny_area_thresh")
        if self.opt.batch_size < 1:
            raise ValueError("--batch_size must be positive")
        if self.opt.num_workers < 0:
            raise ValueError("--num_workers must be non-negative")
        if self.opt.lr <= 0.0:
            raise ValueError("--lr must be positive")
        self.opt.mean, self.opt.std = resolve_norm_stats(self.opt)
        validate_stats_provenance(self.opt)
        return self.opt
