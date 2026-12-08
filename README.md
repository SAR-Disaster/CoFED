# CoFED: Coupled Flood Extent and Depth

**A Tightly Coupled Framework for Joint Flood Delineation and Depth Estimation in SAR Imagery**

Yukun Fan, Zhongqi Shi, Hong Zhang, Yuzhou Liu, Shenghan Wang, Mingyang Song, Yazhe Xie, and Yixian Tang

**HarmoSSM** detects newly inundated areas from bi-temporal SAR imagery; **CCDepth** estimates water depth from the detected extent and a DEM.

![CoFED research framework](assets/CoFED.jpg)

## Installation and weights

Use Python 3.11 and run the commands below from this directory. Install [PyTorch 2.4.0 and torchvision 0.19.0](https://pytorch.org/get-started/locally/) for your hardware, then:

```bash
python -m pip install -r HarmoSSM/requirements.txt
python -m pip install ./CCDepth
git clone https://github.com/facebookresearch/dinov3.git /external/dinov3
git -C /external/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
```

[MMCV](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) requires compiled operations matching PyTorch and CUDA; `mmcv-lite` is insufficient. GPU execution also requires a compatible [Mamba/selective-scan build](https://github.com/state-spaces/mamba). Standalone CCDepth only needs `python -m pip install ./CCDepth`.

Download these files separately and replace the example paths in the commands:

| File | Source |
| --- | --- |
| `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` | [Official DINOv3 weights](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) |
| `efficientnet_b2_ra-bcdf34b7.pth` | [EfficientNet-B2 weights](https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b2_ra-bcdf34b7.pth) |

Supply DINOv3 source and weight paths explicitly.

## Data organization

### Training and evaluation

Provide aligned image pairs and binary labels with matching filenames in each split:

```text
/data/FloodPairs/
  train/
    A/
    B/
    label/
  val/
    A/
    B/
    label/
```

`A` and `B` contain aligned before/after images. Labels use 0 for background and 1 or 255 for foreground; 255 is not a missing-data label. Use matching filenames and consistent image sizes (default: 256 × 256).

### Prepared scenes and depth inputs

Organize prepared scene inputs as follows:

```text
/data/prepared_scene/
  A/
  B/
  valid/
  tile_manifest.csv
  prepare_report.json
```

`A` and `B` contain paired tiles; `valid` contains their valid-pixel masks. The manifest supplies the actual file paths.

| CSV columns | Contents |
| --- | --- |
| `tile_index`, `tile_id` | Tile order and identity |
| `a_png`, `b_png`, `valid_mask` | Paths relative to the scene directory |
| `top`, `left` | Tile origin in reference-image pixels |
| `height`, `width` | Unpadded tile extent |

A minimal `prepare_report.json` is:

```json
{"source": {"height": 256, "width": 384}, "params": {"tile_size": 256}}
```

Use the actual scene dimensions and tile size. Each image pair and valid mask must have matching square dimensions equal to `tile_size`, divisible by 32. Valid masks use 0 for invalid and 1 for valid pixels. Overlapping tiles are supported; edge padding must match the unpadded extent in the CSV.

Supply the reference raster explicitly. For the two-stage pipeline, its dimensions must match the preparation report; its grid and the single-band DEM must match exactly, with north-up EPSG:4326 coordinates and DEM elevations in meters. Standalone CCDepth accepts a single-band 0/1 flood mask on that same grid. Invalid pixels are excluded; zero and negative terrain elevations remain valid. Empty flood support is rejected. No automatic reprojection or resampling is performed.

## Run

### Train and evaluate

```bash
python HarmoSSM/trainval.py \
  --dataroot /data --dataset FloodPairs --dataset_mode sar \
  --dino-repo /external/dinov3 \
  --dino_weight /weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --backbone_weight /weights/efficientnet_b2_ra-bcdf34b7.pth \
  --checkpoint_dir /outputs/models --name HarmoSSM \
  --stats_mode auto --gpu_ids 0

python HarmoSSM/test.py \
  --dataroot /data --dataset FloodPairs --dataset_mode sar \
  --checkpoint /weights/harmossm_best_primary.pth \
  --dino-repo /external/dinov3 \
  --dino_weight /weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --backbone_weight /weights/efficientnet_b2_ra-bcdf34b7.pth \
  --report_json /outputs/evaluation.json --gpu_ids 0
```

Use the actual saved checkpoint path for evaluation and prediction. Training starts from pretrained backbones. `--stats_mode auto` updates normalization when training image membership changes. The best model and threshold are selected by validation flood IoU. Evaluation uses the `val` split; add `--save_test --prediction_dir /outputs/predictions` to save masks.

For a short training run, add `--num_epochs 1 --max_train_steps 1 --max_val_steps 1 --batch_size 2 --num_workers 0`. For CPU training, use `--gpu_ids -1 --no-amp`.

### Predict an image pair

```bash
python HarmoSSM/run.py \
  --checkpoint /weights/harmossm_best_primary.pth \
  --dino-repo /external/dinov3 \
  --dino_weight /weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --backbone_weight /weights/efficientnet_b2_ra-bcdf34b7.pth \
  --img_A /data/before.png --img_B /data/after.png \
  --output /outputs/pair.png --gpu_ids 0
```

Use aligned, equally sized square images with sides divisible by 32, normally 256 × 256. Prediction uses the checkpoint's normalization and selected threshold; supply `--threshold` if the checkpoint lacks one. The output is a 0/255 image mask, without the geographic grid required by CCDepth.

### Run detection and depth estimation

```bash
python run_pipeline.py \
  --tiles-root /data/prepared_scene \
  --reference-image /data/scene_grid.tif \
  --dem /data/dem.tif \
  --checkpoint /weights/harmossm_best_primary.pth \
  --dino-repo /external/dinov3 \
  --dino-weights /weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --backbone-weight /weights/efficientnet_b2_ra-bcdf34b7.pth \
  --output-dir /outputs/new_scene --gpu-ids 0
```

The output directory must be empty. The stitched prediction retains all detected patches; no small-blob filter is applied, so results can differ from workflows using that filter. For scene detection alone, see `python HarmoSSM/scripts/infer_sar_scene_tiles.py --help`.

### Run or resume CCDepth

Copy [the example configuration](CCDepth/config.example.json) to `/work/depth.json` and set `runtime.mask`, `runtime.dem`, and `runtime.output_dir`. Relative paths resolve from the configuration directory. Use a new output directory for each new run.

```bash
python -m ccdepth_local check --config /work/depth.json
python -m ccdepth_local run --config /work/depth.json
python -m ccdepth_local run --config /work/depth.json --resume
python -m ccdepth_local audit --run-dir /outputs/depth
```

Keep the original inputs and configuration for recovery. Resume uses the current three-file format; start a new output directory for older runs. If the pipeline stops during depth estimation, resume using `/outputs/new_scene/depth_config.json` instead. `runtime.solver_backend` accepts `python_reference`, `numba_serial`, or `numba_parallel`; the Numba backends require Numba.

## Outputs

The pipeline writes the detection report and `change/mosaic/change_binary.tif` under its output directory. The geographic mask uses 0 for background, 1 for change, and 255 for NoData. Depth products are written under `depth/`:

| File | Contents |
| --- | --- |
| `CCDepth.tif` | Estimated flood depth (m) |
| `CCDepth_WSE.tif` | Water-surface elevation |
| `CCDepth_WSE_gradient_solved.tif` | Water-surface gradient |

Floating outputs use NoData `-9999`; missing depth is not zero depth. Standalone CCDepth writes these products to `runtime.output_dir`.

## Citation

```bibtex
@unpublished{fan_cofed,
  title  = {A Tightly Coupled Framework for Joint Flood Delineation and Depth Estimation in {SAR} Imagery},
  author = {Fan, Yukun and Shi, Zhongqi and Zhang, Hong and Liu, Yuzhou and
            Wang, Shenghan and Song, Mingyang and Xie, Yazhe and Tang, Yixian},
  note   = {Unpublished manuscript}
}
```

Original code: [MIT](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md).
