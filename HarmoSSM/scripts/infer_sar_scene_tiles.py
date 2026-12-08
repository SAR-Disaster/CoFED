from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence
import numpy as np
import rasterio
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from utils.prediction import foreground_probability, threshold_probability
from model.engine import build_harmossm_engine
from model.backbones import DEFAULT_BACKBONE_WEIGHT
from model.checkpointing import (
    apply_checkpoint_model_config,
    checkpoint_data_config,
    checkpoint_model_config,
    extract_network_state,
    load_checkpoint_payload,
    resolve_inference_threshold,
)
from model.modules.dino_meta import resolve_dino_arch, resolve_dino_fusion_layers
from option import configure_external_sources, prepare_inference_stats
from option import (
    Options,
    _validate_backbone_weight_path,
    resolve_norm_stats,
    validate_stats_provenance,
)

PROB_NODATA = -1.0
BINARY_NODATA = 255


class TileDataset(Dataset):

    def __init__(self, tiles_root: Path, mean: list[float], std: list[float]):
        self.tiles_root = tiles_root
        self.manifest_path = tiles_root / "tile_manifest.csv"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest: {self.manifest_path}")
        with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Manifest is empty: {self.manifest_path}")
        self.rows = sorted(rows, key=lambda row: int(row["tile_index"]))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(tuple(mean), tuple(std))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        img_a = Image.open(self.tiles_root / row["a_png"]).convert("RGB")
        img_b = Image.open(self.tiles_root / row["b_png"]).convert("RGB")
        with rasterio.open(self.tiles_root / row["valid_mask"]) as ds_mask:
            valid_mask = ds_mask.read(1).astype(np.uint8, copy=False)
        return {
            "tile_id": row["tile_id"],
            "top": int(row["top"]),
            "left": int(row["left"]),
            "height": int(row["height"]),
            "width": int(row["width"]),
            "img1": self.normalize(self.to_tensor(img_a)),
            "img2": self.normalize(self.to_tensor(img_b)),
            "valid_mask": torch.from_numpy(valid_mask.copy()),
        }


def _path_candidates(path: Path) -> list[Path]:
    if path.is_absolute():
        return [path]
    return [
        (Path.cwd() / path).resolve(),
        (PROJECT_ROOT / path).resolve(),
        (REPO_ROOT / path).resolve(),
    ]


def resolve_existing_path(
    path_like: str | Path, *, expect_file: bool | None = None
) -> Path:
    path = Path(path_like).expanduser()
    candidates = _path_candidates(path)
    for candidate in candidates:
        if expect_file is True and candidate.is_file():
            return candidate
        if expect_file is False and candidate.is_dir():
            return candidate
        if expect_file is None and candidate.exists():
            return candidate
    return candidates[0]


def resolve_output_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def resolve_project_output_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def build_parser(
    description: str = "Infer HarmoSSM on SAR scene tiles",
    defaults: dict[str, object] | None = None,
) -> argparse.ArgumentParser:
    opt_builder = Options()
    opt_builder.init()
    parser = opt_builder.parser
    parser.set_defaults(name="HarmoSSM", batch_size=8, num_workers=4, stats_file="")
    parser.description = description
    parser.add_argument("--tiles-root", type=Path, required=True)
    parser.add_argument(
        "--reference-image",
        type=Path,
        required=True,
        help="Full-scene reference GeoTIFF.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--skip-tiles",
        action="store_true",
        default=True,
        help="Save only the scene mask.",
    )
    if defaults:
        parser.set_defaults(**defaults)
    return parser


def parse_args(
    argv: Sequence[str] | None = None,
    defaults: dict[str, object] | None = None,
    description: str = "Infer HarmoSSM on SAR scene tiles",
) -> argparse.Namespace:
    return build_parser(description=description, defaults=defaults).parse_args(argv)


def collect_explicit_arguments(argv: Sequence[str] | None) -> set[str]:
    args = list(sys.argv[1:] if argv is None else argv)
    return {
        token[2:].split("=", 1)[0].replace("-", "_")
        for token in args
        if token.startswith("--")
    }


def _resolve_model_weight_path(path_like: str | Path) -> str:
    path = Path(path_like).expanduser()
    for candidate in _path_candidates(path):
        if candidate.is_file():
            return str(candidate)
    return str(path)


def parse_and_prepare(
    argv: Sequence[str] | None = None,
    *,
    defaults: dict[str, object] | None = None,
    description: str = "Infer HarmoSSM on SAR scene tiles",
    create_output_dirs: bool = True,
) -> tuple[argparse.Namespace, dict[str, object]]:
    explicit_arguments = collect_explicit_arguments(argv)
    opt = parse_args(argv=argv, defaults=defaults, description=description)
    opt.tiles_root = resolve_existing_path(opt.tiles_root, expect_file=False)
    if not opt.checkpoint:
        raise ValueError("--checkpoint is required for scene inference")
    opt.checkpoint = resolve_existing_path(opt.checkpoint, expect_file=True)
    opt.output_dir = resolve_output_path(opt.output_dir)
    if not opt.tiles_root.is_dir():
        raise FileNotFoundError(f"Tiles root not found: {opt.tiles_root}")
    if not opt.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {opt.checkpoint}")
    checkpoint_payload = load_checkpoint_payload(opt.checkpoint, map_location="cpu")
    model_config = checkpoint_model_config(checkpoint_payload)
    opt = apply_checkpoint_model_config(opt, model_config, explicit_arguments)
    data_config = checkpoint_data_config(checkpoint_payload) or {}
    opt.threshold, opt.threshold_source = resolve_inference_threshold(
        checkpoint_payload, explicit_threshold=opt.threshold
    )
    if not opt.stats_file and (not (opt.mean and opt.std)):
        raise ValueError("Inference requires --stats_file or both --mean and --std")
    if str(opt.dataset_mode) == "auto":
        opt.dataset_mode = (
            "sar" if str(opt.dataset).startswith("S1GFloods") else "default"
        )
    if opt.disable_soft_alignment:
        opt.align_on_levels = []
    else:
        opt.align_on_levels = sorted(
            {int(v) for v in getattr(opt, "align_on_levels", [1, 2, 3])}
        )
        invalid_align_levels = [v for v in opt.align_on_levels if v not in {1, 2, 3}]
        if invalid_align_levels:
            raise ValueError(
                f"--align_on_levels only supports P1/P2/P3, got {invalid_align_levels}"
            )
    opt.dataroot = str(resolve_existing_path(opt.dataroot, expect_file=False))
    if opt.stats_file:
        opt.stats_file = str(resolve_existing_path(opt.stats_file, expect_file=True))
    opt.checkpoint_dir = str(resolve_project_output_path(opt.checkpoint_dir))
    opt.dino_weight = _resolve_model_weight_path(opt.dino_weight)
    if opt.backbone_weight:
        opt.backbone_weight = _resolve_model_weight_path(opt.backbone_weight)
        _validate_backbone_weight_path(str(opt.backbone_weight))
    str_ids = str(opt.gpu_ids).split(",")
    opt.gpu_ids = []
    for str_id in str_ids:
        gid = int(str_id)
        if gid >= 0:
            opt.gpu_ids.append(gid)
    if opt.gpu_ids and torch.cuda.is_available():
        torch.cuda.set_device(opt.gpu_ids[0])
        print(f"[INFO] Using CUDA device {opt.gpu_ids[0]}")
    else:
        opt.gpu_ids = []
        print(
            "[WARN] CUDA is unavailable or gpu_ids is empty; inference will run on CPU"
        )
    opt.phase = "test"
    opt.dino_arch = resolve_dino_arch(opt.dino_arch, opt.dino_weight)
    opt.dino_fusion_layers = resolve_dino_fusion_layers(
        opt.dino_arch, opt.dino_fusion_layers
    )
    configure_external_sources(opt)
    prepare_inference_stats(opt, explicit_arguments)
    opt.mean, opt.std = resolve_norm_stats(opt)
    validate_stats_provenance(opt)
    opt.mosaic_dir = opt.output_dir / "mosaic"
    if create_output_dirs:
        opt.output_dir.mkdir(parents=True, exist_ok=True)
        opt.mosaic_dir.mkdir(parents=True, exist_ok=True)
    return (opt, checkpoint_payload)


def load_model(opt: argparse.Namespace, checkpoint_payload: dict[str, object]):
    model = build_harmossm_engine(opt)
    model.model.load_state_dict(extract_network_state(checkpoint_payload), strict=True)
    model.eval()
    return model


def load_prepare_report(tiles_root: Path) -> dict[str, object]:
    report_path = tiles_root / "prepare_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing prepare report: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def resolve_source_path(path_str: str) -> Path:
    return resolve_existing_path(path_str, expect_file=True)


def build_blend_weight(size: int) -> np.ndarray:
    if size <= 1:
        return np.ones((size, size), dtype=np.float64)
    axis = np.hanning(size).astype(np.float64)
    if float(axis.max()) <= 0.0:
        axis = np.ones((size,), dtype=np.float64)
    axis = np.clip(axis, 0.001, None)
    return np.clip(np.outer(axis, axis).astype(np.float64), 0.001, None)


def write_geotiff(
    source_path: Path,
    out_path: Path,
    arr: np.ndarray,
    dtype: str,
    nodata: float | int | None,
) -> None:
    with rasterio.open(source_path) as src:
        profile = src.profile.copy()
    profile.update(
        {
            "driver": "GTiff",
            "height": arr.shape[0],
            "width": arr.shape[1],
            "count": 1,
            "dtype": dtype,
            "compress": "LZW",
            "nodata": nodata,
        }
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr, 1)


def build_model_report(opt: argparse.Namespace) -> dict[str, object]:
    return {
        "architecture": "HarmoSSM",
        "backbone": opt.backbone,
        "fpn_channels": int(opt.fpn_channels),
        "deform_groups": int(opt.deform_groups),
        "gamma_mode": opt.gamma_mode,
        "beta_mode": opt.beta_mode,
        "disable_soft_alignment": bool(getattr(opt, "disable_soft_alignment", False)),
        "align_window": int(opt.align_window),
        "align_points": int(opt.align_points),
        "align_heads": int(opt.align_heads),
        "align_on_levels": [int(v) for v in opt.align_on_levels],
        "align_qkv_bias": bool(opt.align_qkv_bias),
        "align_offset_groups": int(opt.align_offset_groups),
        "num_change_queries": int(getattr(opt, "num_change_queries", 16)),
        "cqi_heads": int(getattr(opt, "cqi_heads", 4)),
        "decoder": "oscd_v1",
        "decoder_channels": 128,
        "ssm_state_dim": 1,
        "ssm_directions": 4,
        "context_levels": [3, 4, 5],
        "detail_levels": [2, 1],
        "dino_arch": opt.dino_arch,
        "dino_weight": str(opt.dino_weight),
        "dino_fusion_layers": [int(v) for v in opt.dino_fusion_layers],
        "dino_input_norm": "imagenet",
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    defaults: dict[str, object] | None = None,
    description: str = "Infer HarmoSSM on prepared scene tiles",
) -> None:
    opt, payload = parse_and_prepare(
        argv=argv, defaults=defaults, description=description
    )
    prepare_report = load_prepare_report(opt.tiles_root)
    source = prepare_report["source"]
    source_pre = opt.reference_image.expanduser().resolve()
    full_height, full_width = int(source["height"]), int(source["width"])
    tile_size = int(prepare_report["params"]["tile_size"])
    if tile_size < 32 or tile_size % 32:
        raise ValueError("tile_size must be a positive multiple of 32")
    with rasterio.open(source_pre) as ref:
        if ref.crs is None or ref.shape != (full_height, full_width):
            raise ValueError(
                "Reference image must have a CRS and match prepare_report dimensions"
            )
    dataset = TileDataset(opt.tiles_root, opt.mean, opt.std)
    for row in dataset.rows:
        top, left, height, width = [
            int(row[k]) for k in ("top", "left", "height", "width")
        ]
        if (
            min(top, left) < 0
            or min(height, width) <= 0
            or height > tile_size
            or width > tile_size
            or top + height > full_height
            or left + width > full_width
        ):
            raise ValueError(f'Invalid tile window: {row["tile_id"]}')
        for key in ("a_png", "b_png"):
            with Image.open(opt.tiles_root / row[key]) as img:
                if img.size != (tile_size, tile_size):
                    raise ValueError(
                        f"Expected square padded tiles of size {tile_size}: {row[key]}"
                    )
        with rasterio.open(opt.tiles_root / row["valid_mask"]) as mask:
            values = mask.read(1)
            if (
                mask.count != 1
                or values.shape != (tile_size, tile_size)
                or not np.isin(values, [0, 1]).all()
            ):
                raise ValueError(f'Invalid binary validity mask: {row["valid_mask"]}')
    dataloader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=int(opt.num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    accum_prob = np.zeros((full_height, full_width), dtype=np.float64)
    accum_weight = np.zeros((full_height, full_width), dtype=np.float64)
    base_weight = build_blend_weight(tile_size)
    model = load_model(opt, payload)
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Infer tiles"):
            logits = model.inference(
                batch["img1"].to(model.device), batch["img2"].to(model.device)
            )
            probs = foreground_probability(logits).cpu().numpy()
            valid_masks = batch["valid_mask"].cpu().numpy().astype(bool)
            for idx in range(probs.shape[0]):
                top, left, height, width = [
                    int(batch[k][idx]) for k in ("top", "left", "height", "width")
                ]
                valid = valid_masks[idx, :height, :width]
                weight = base_weight[:height, :width] * valid
                if not np.any(weight > 0):
                    continue
                tile_prob = probs[idx, :height, :width]
                accum_prob[top : top + height, left : left + width] += (
                    tile_prob * weight
                )
                accum_weight[top : top + height, left : left + width] += weight
    valid_output = accum_weight > 0
    prob_map = np.full((full_height, full_width), PROB_NODATA, dtype=np.float64)
    prob_map[valid_output] = accum_prob[valid_output] / np.maximum(
        accum_weight[valid_output], 1e-6
    )
    binary_map = np.full((full_height, full_width), BINARY_NODATA, dtype=np.uint8)
    binary_map[valid_output] = threshold_probability(
        prob_map[valid_output], opt.threshold
    ).astype(np.uint8)
    binary_path = opt.mosaic_dir / "change_binary.tif"
    write_geotiff(source_pre, binary_path, binary_map, "uint8", BINARY_NODATA)
    report = {
        "tiles_root": str(opt.tiles_root),
        "checkpoint": str(opt.checkpoint),
        "threshold": float(opt.threshold),
        "threshold_source": opt.threshold_source,
        "mean": opt.mean,
        "std": opt.std,
        "total_tiles": len(dataset),
        "valid_pixels": int(valid_output.sum()),
        "flood_pixels": int((binary_map == 1).sum()),
        "output_files": {"change_binary_tif": str(binary_path)},
        "blob_filter": {"enabled": False},
        "source_image": str(source_pre),
        "source_shape": [full_height, full_width],
        "model_config": build_model_report(opt),
    }
    (opt.output_dir / "infer_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Saved {binary_path}")


if __name__ == "__main__":
    main()
