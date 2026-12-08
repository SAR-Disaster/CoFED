from option import configure_external_sources, prepare_inference_stats
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from data.tif_io import is_tiff_path, read_sar_tif
from utils.prediction import foreground_probability, threshold_probability
from model.engine import build_harmossm_engine
from model.checkpointing import (
    apply_checkpoint_model_config,
    checkpoint_data_config,
    checkpoint_model_config,
    extract_network_state,
    load_checkpoint_payload,
    resolve_inference_threshold,
)
from option import (
    Options,
    _resolve_existing_project_path,
    _resolve_project_output_path,
    _resolve_repo_relative_path,
    _validate_backbone_weight_path,
    resolve_norm_stats,
    validate_stats_provenance,
)
from model.modules.dino_meta import resolve_dino_arch, resolve_dino_fusion_layers


def build_parser() -> ArgumentParser:
    opt_builder = Options()
    opt_builder.init()
    parser = opt_builder.parser
    parser.set_defaults(name="HarmoSSM")
    parser.add_argument("--img_A", required=True, help="Time-A image.")
    parser.add_argument("--img_B", required=True, help="Time-B image.")
    parser.add_argument(
        "--output",
        type=str,
        default="./outputs/run_pred.png",
        help="Output 0/255 mask.",
    )
    return parser


def parse_and_prepare() -> tuple[object, dict]:
    parser = build_parser()
    opt = parser.parse_args()
    if not opt.checkpoint:
        parser.error("--checkpoint is required for pair inference")
    explicit_arguments = {
        token[2:].split("=", 1)[0].replace("-", "_")
        for token in sys.argv[1:]
        if token.startswith("--")
    }
    opt.checkpoint = _resolve_existing_project_path(opt.checkpoint)
    payload = load_checkpoint_payload(opt.checkpoint, map_location="cpu")
    checkpoint_config = checkpoint_model_config(payload)
    opt = apply_checkpoint_model_config(opt, checkpoint_config, explicit_arguments)
    data_config = checkpoint_data_config(payload) or {}
    opt.threshold, opt.threshold_source = resolve_inference_threshold(
        payload, explicit_threshold=opt.threshold
    )
    if opt.dataset_mode == "auto":
        if str(opt.dataset).startswith("S1GFloods"):
            opt.dataset_mode = "sar"
        else:
            opt.dataset_mode = "default"
    str_ids = opt.gpu_ids.split(",")
    opt.gpu_ids = []
    for str_id in str_ids:
        gid = int(str_id)
        if gid >= 0:
            opt.gpu_ids.append(gid)
    if torch.cuda.is_available() and opt.gpu_ids:
        torch.cuda.set_device(opt.gpu_ids[0])
    opt.phase = "test"
    opt.batch_size = 1
    opt.num_workers = 0
    opt.dataroot = _resolve_existing_project_path(opt.dataroot)
    if opt.stats_file:
        opt.stats_file = _resolve_existing_project_path(opt.stats_file)
    opt.checkpoint_dir = _resolve_project_output_path(opt.checkpoint_dir)
    opt.output = _resolve_project_output_path(opt.output)
    opt.dino_weight = _resolve_repo_relative_path(opt.dino_weight)
    if opt.backbone_weight:
        _validate_backbone_weight_path(opt.backbone_weight)
        opt.backbone_weight = _resolve_repo_relative_path(opt.backbone_weight)
    opt.dino_arch = resolve_dino_arch(opt.dino_arch, opt.dino_weight)
    opt.dino_fusion_layers = resolve_dino_fusion_layers(
        opt.dino_arch, opt.dino_fusion_layers
    )
    configure_external_sources(opt)
    prepare_inference_stats(opt, explicit_arguments)
    opt.mean, opt.std = resolve_norm_stats(opt)
    validate_stats_provenance(opt)
    return (opt, payload)


def load_image(path, to_tensor, normalize):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} does not exist.")
    if is_tiff_path(path):
        tensor = normalize(read_sar_tif(path)).unsqueeze(0)
        return (None, tensor)
    img = Image.open(path).convert("RGB")
    tensor = normalize(to_tensor(img)).unsqueeze(0)
    return (img, tensor)


def main():
    opt, payload = parse_and_prepare()
    os.makedirs(os.path.dirname(opt.output) or ".", exist_ok=True)
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(tuple(opt.mean), tuple(opt.std))
    _, img_A = load_image(opt.img_A, to_tensor, normalize)
    _, img_B = load_image(opt.img_B, to_tensor, normalize)
    if (
        img_A.shape != img_B.shape
        or img_A.shape[-2] != img_A.shape[-1]
        or img_A.shape[-1] < 32
        or img_A.shape[-1] % 32
    ):
        raise ValueError(
            "Image pairs must have equal square dimensions divisible by 32"
        )
    model = build_harmossm_engine(opt)
    model.model.load_state_dict(extract_network_state(payload), strict=True)
    model.eval()
    img_A = img_A.to(model.device)
    img_B = img_B.to(model.device)
    with torch.no_grad():
        pred = model.inference(img_A, img_B)
        pred_prob = foreground_probability(pred)
        pred = threshold_probability(pred_prob, opt.threshold).long()
        pred_img = Image.fromarray(
            (pred[0].cpu().detach().numpy() * 255).astype("uint8")
        )
        pred_img.save(opt.output)
        print(
            f"Saved prediction to {opt.output} (threshold={opt.threshold:.2f}, source={opt.threshold_source})"
        )


if __name__ == "__main__":
    main()
