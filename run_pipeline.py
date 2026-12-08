import argparse
import json
from pathlib import Path
import subprocess
import sys

import rasterio

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "CCDepth"))

from ccdepth_local.config import load_config
from ccdepth_local.grid import alignment_report
from ccdepth_local.pipeline import check_inputs, prepare, solve


def existing_file(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File does not exist: {path}")
    return path


def existing_directory(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Directory does not exist: {path}")
    return path


def positive_integer(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be positive")
    return number


def validate_reference_grid(reference: Path, dem: Path) -> None:
    with rasterio.open(reference) as source, rasterio.open(dem) as terrain:

        class ReferenceGrid:
            count = 1

            def __getattr__(self, name: str):
                return getattr(source, name)

        alignment_report(ReferenceGrid(), terrain, mode="strict_v1")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict flood extent and estimate depth."
    )
    parser.add_argument("--tiles-root", required=True, type=existing_directory)
    parser.add_argument("--reference-image", required=True, type=existing_file)
    parser.add_argument("--dem", required=True, type=existing_file)
    parser.add_argument("--checkpoint", required=True, type=existing_file)
    parser.add_argument("--dino-repo", required=True, type=existing_directory)
    parser.add_argument("--dino-weights", required=True, type=existing_file)
    parser.add_argument("--backbone-weight", required=True, type=existing_file)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stats-file", type=existing_file)
    parser.add_argument(
        "--gpu-ids", default="-1", help="GPU IDs; -1 for CPU."
    )
    parser.add_argument("--batch-size", default=1, type=positive_integer)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument(
        "--threshold", type=float, help="Prediction threshold; defaults to checkpoint selection."
    )
    parser.add_argument(
        "--solver-backend",
        choices=["python_reference", "numba_serial", "numba_parallel"],
        default="python_reference",
    )
    parser.add_argument("--threads", default=4, type=positive_integer)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if not (args.tiles_root / "tile_manifest.csv").is_file():
        parser.error("--tiles-root must contain tile_manifest.csv")
    validate_reference_grid(args.reference_image, args.dem)
    output = args.output_dir.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(
            "Use an empty output directory. For interrupted depth runs, use the CCDepth resume command."
        )
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "HarmoSSM/scripts/infer_sar_scene_tiles.py"),
        "--tiles-root",
        str(args.tiles_root),
        "--reference-image",
        str(args.reference_image),
        "--checkpoint",
        str(args.checkpoint),
        "--dino-repo",
        str(args.dino_repo),
        "--dino_weight",
        str(args.dino_weights),
        "--backbone_weight",
        str(args.backbone_weight),
        "--output-dir",
        str(output / "change"),
        "--gpu_ids",
        args.gpu_ids,
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
    ]
    if args.stats_file is not None:
        command.extend(["--stats_file", str(args.stats_file)])
    if args.threshold is not None:
        command.extend(["--threshold", str(args.threshold)])
    subprocess.run(command, check=True, cwd=ROOT)
    config_path = output / "depth_config.json"
    configuration = {
        "algorithm": {},
        "runtime": {
            "mask": str(output / "change/mosaic/change_binary.tif"),
            "dem": str(args.dem),
            "output_dir": str(output / "depth"),
            "solver_backend": args.solver_backend,
            "alignment_mode": "strict_v1",
            "threads": args.threads,
        },
    }
    config_path.write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    config = load_config(config_path)
    inputs = check_inputs(config)
    prepare(config)
    result = solve(output / "depth", expected_config=config)
    report = {
        "status": result["status"],
        "flood_mask": configuration["runtime"]["mask"],
        "depth_directory": configuration["runtime"]["output_dir"],
        "depth_config": str(config_path),
        "supported_pixels": inputs["counts"]["support"],
        "small_blob_filter": False,
        "resampling": False,
        "depth_audit": result["audit"],
    }
    (output / "pipeline_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"COMPLETE: flood mask and depth products are in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
