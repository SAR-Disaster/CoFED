from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window
from .contracts import GridSpec
from .products import FORMAT_VERSION, PRODUCTS
from .workspace import WorkState, close_maps


def completed_metadata(root):
    root = Path(root)
    result_files = list(root.glob("*Depth*.tif"))
    for path in result_files:
        with rasterio.open(path) as ds:
            for namespace in ("CCDEPTH", "CFDEPTH"):
                run = ds.tags(ns=namespace).get("run")
                if run and json.loads(run).get("format") != FORMAT_VERSION:
                    raise ValueError(
                        "Old result format; rerun in a new output directory"
                    )
    if any(path.name not in PRODUCTS for path in result_files):
        raise ValueError("Unsupported result files; rerun in a new output directory")
    if not all((root / name).is_file() for name in PRODUCTS):
        return None
    reports = []
    for name in PRODUCTS:
        with rasterio.open(root / name) as ds:
            tags = ds.tags(ns="CCDEPTH")
            if tags.get("complete") != "true":
                return None
            if tags.get("product") != name:
                raise ValueError("Product identity mismatch")
            reports.append(json.loads(tags["run"]))
    if any(r != reports[0] for r in reports):
        return None
    report = reports[0]
    if (
        report.get("format") != FORMAT_VERSION
        or report.get("identity", {}).get("format") != FORMAT_VERSION
    ):
        raise ValueError("Old result format; rerun in a new output directory")
    if report.get("product_namespace") != "CCDEPTH":
        raise ValueError("Product namespace mismatch")
    if set(report.get("pixel_hashes", {})) != set(PRODUCTS):
        raise ValueError("Product hash manifest mismatch")
    return report


def publish(root, cfg, products, selected, summary):
    root = Path(root)
    dest = root / ".work/prepared"
    stage = root / ".work/publish"
    stage.mkdir(exist_ok=True)
    with WorkState(root) as state:
        g = GridSpec(**state.get("grid"))
        report = dict(
            format=FORMAT_VERSION,
            product_namespace="CCDEPTH",
            status="COMPLETE",
            whole_scene=selected is None,
            identity=state.get("identity"),
            config=cfg,
            grid=asdict(g),
            alignment=state.get("inputs").get("metadata", {}).get("alignment"),
            prepare=state.get("prepare"),
            solve=summary,
        )
    report["baseline"] = report["identity"]["baseline"]
    maps = {
        k: np.load(dest / (k + ".npy"), mmap_mode="r") for k in ("lookup", "labels")
    }
    hashes = {}
    try:
        for name, (dtype, nodata) in PRODUCTS.items():
            digest = hashlib.sha256()
            with rasterio.open(
                stage / name,
                "w",
                driver="GTiff",
                height=g.height,
                width=g.width,
                count=1,
                dtype=dtype,
                crs=g.crs,
                transform=Affine(*g.transform),
                nodata=nodata,
                tiled=True,
                compress="deflate",
                BIGTIFF="IF_SAFER",
                NUM_THREADS="2",
            ) as dst:
                for y in range(0, g.height, 256):
                    h = min(256, g.height - y)
                    ix = maps["lookup"][y : y + h]
                    valid = ix >= 0
                    if selected:
                        valid &= np.isin(maps["labels"][y : y + h], list(selected))
                    a = np.full((h, g.width), nodata, dtype=dtype)
                    a[valid] = products[name][ix[valid]]
                    dst.write(a, 1, window=Window(0, y, g.width, h))
                    digest.update(a.tobytes())
            hashes[name] = digest.hexdigest()
    finally:
        close_maps(*maps.values())
    report["pixel_hashes"] = hashes
    for name in PRODUCTS:
        with rasterio.open(stage / name, "r+") as dst:
            dst.update_tags(
                ns="CCDEPTH",
                complete="true",
                product=name,
                run=json.dumps(report, allow_nan=False),
            )
    audit(stage)
    for name in PRODUCTS:
        os.replace(stage / name, root / name)
    return audit(root)


def audit(root):
    root = Path(root)
    report = completed_metadata(root)
    if report is None:
        raise ValueError("Incomplete TIFF publication; resume the run")
    g = GridSpec(**report["grid"])
    success = positive = 0
    digests = {name: hashlib.sha256() for name in PRODUCTS}
    with ExitStack() as stack:
        datasets = {
            name: stack.enter_context(rasterio.open(root / name)) for name in PRODUCTS
        }
        for name, ds in datasets.items():
            dtype, nodata = PRODUCTS[name]
            if (
                ds.shape != g.shape
                or ds.crs != rasterio.crs.CRS.from_string(g.crs)
                or tuple(ds.transform)[:6] != tuple(g.transform)
            ):
                raise ValueError("Product grid changed")
            if ds.count != 1 or ds.dtypes[0] != dtype or ds.nodata != nodata:
                raise ValueError("Product encoding changed")
        for y in range(0, g.height, 256):
            h = min(256, g.height - y)
            win = Window(0, y, g.width, h)
            arrays = {name: ds.read(1, window=win) for name, ds in datasets.items()}
            for name, a in arrays.items():
                digests[name].update(a.tobytes())
                if not np.isfinite(a[a != -9999]).all():
                    raise ValueError("Non-finite product values")
            wse = arrays["CCDepth_WSE.tif"]
            solved = wse != -9999
            depth = arrays["CCDepth.tif"]
            valid_depth = depth != -9999
            if np.any(valid_depth & ~solved) or np.any(depth[valid_depth] <= 0):
                raise ValueError("Depth domain mismatch")
            gradient = arrays["CCDepth_WSE_gradient_solved.tif"]
            valid_gradient = gradient != -9999
            start, end = max(0, y - 1), min(g.height, y + h + 1)
            halo = (
                datasets["CCDepth_WSE.tif"].read(
                    1, window=Window(0, start, g.width, end - start)
                )
                != -9999
            )
            padded = np.pad(halo, ((1, 1), (1, 1)), constant_values=False)
            offset = y - start + 1
            has_neighbor = (
                padded[offset - 1 : offset + h - 1, 1:-1]
                | padded[offset + 1 : offset + h + 1, 1:-1]
                | padded[offset : offset + h, :-2]
                | padded[offset : offset + h, 2:]
            )
            if not np.array_equal(valid_gradient, solved & has_neighbor) or np.any(
                gradient[valid_gradient] < 0
            ):
                raise ValueError("Gradient domain mismatch")
            success += int(solved.sum())
            positive += int(valid_depth.sum())
    if {k: v.hexdigest() for k, v in digests.items()} != report["pixel_hashes"]:
        raise ValueError("Product checksum mismatch")
    expected = report["solve"]
    counts = expected["pixels_by_status"]
    if set(counts) != {"0", "3", "4", "5"} or any(
        not isinstance(v, int) or v < 0 for v in counts.values()
    ):
        raise ValueError("Invalid pixel accounting")
    if (
        success != counts["3"] + counts["4"]
        or sum(expected["counts"].values()) != expected["components"]
    ):
        raise ValueError("Component/pixel accounting mismatch")
    weak_pixels = expected.get("weak_boundary_pixels", 0)
    if not 0 <= weak_pixels <= success:
        raise ValueError("Weak boundary accounting mismatch")
    if (
        weak_pixels
        and report["config"]["runtime"].get("coverage_mode", "baseline_v1")
        != "weak_boundary_v1"
    ):
        raise ValueError("Unexpected weak boundary estimates")
    if report["whole_scene"] and (
        sum(counts.values()) != report["prepare"]["support_pixels"]
        or expected["components"] != report["prepare"]["components"]
    ):
        raise ValueError("Whole-scene coverage mismatch")
    return report | dict(
        audit=dict(
            passed=True,
            pixels_by_status=counts,
            solved_pixels=success,
            positive_depth_pixels=positive,
            solved_fraction=success / max(1, sum(counts.values())),
        )
    )
