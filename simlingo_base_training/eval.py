import json
import os
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from simlingo_base_training.utils.custom_types import DrivingInput
import simlingo_base_training.config  # 触发 ConfigStore 注册 model/distill_lang 等 config group
from team_code.simlingo_utils import project_points, get_camera_intrinsics, get_camera_extrinsics

# ---- 硬编码配置，按需修改 ----
STAGE2_CKPT = os.environ.get("STAGE2_CKPT", "/work/hdd/bgpb/zhua/lang_distill/outputs/2026_05_23_06_13_07_distill_language/checkpoints/epoch=007.ckpt")
# STAGE2_CKPT = os.environ.get("STAGE2_CKPT", "/work/hdd/bgpb/zhua/lang_distill/outputs/2026_05_27_06_06_32_distill_language/checkpoints/epoch=001.ckpt")
STAGE1_CKPT = os.environ.get("STAGE1_CKPT", "/work/hdd/bgpb/zhua/stu_ckpt")                 # 留空用 config 里的默认值
CRASH_DUMP = os.environ.get("CRASH_DUMP", "/work/hdd/bgpb/zhua/carlaout/crash/144/viz/144RouteScenario_24098_rep0_Town12_InterurbanActorFlow_1_6_05_27_15_00_33/collision_dump/lane_invasion_step279_20260527_150218.pt")                   # crash dump .pt 路径
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "30"))
DEVICE = os.environ.get("DEVICE", "cuda")


def _load_stage2_from_ckpt(ckpt_path, cfg, device):
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

    if os.path.isdir(ckpt_path):
        pt = os.path.join(ckpt_path, "pytorch_model.pt")
        if os.path.exists(pt):
            state_dict = torch.load(pt, map_location="cpu")
        elif os.path.exists(os.path.join(ckpt_path, "latest")):
            state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_path)
        else:
            raise FileNotFoundError(
                f"Checkpoint 目录 {ckpt_path} 下既没有 pytorch_model.pt 也没有 latest 文件"
            )
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}

    mc = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model = hydra.utils.instantiate(mc, _recursive_=True).to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.student.eval()
    return model


@torch.no_grad()
def generate_language_stage2(model, driving_input):
    """Generate commentary and predicted route from Stage 2 model for a single frame."""
    s_img = driving_input.camera_images

    s_vis_raw, _ = model.student.vision_model.forward(s_img, image_sizes=None)
    s_vis = model.student.language_projection(s_vis_raw)
    if model.perceiver is not None:
        s_vis = model.perceiver(s_vis)

    vision_embeds, _ = model.student.get_fixed_input_embeds(
        driving_input, vision_embeds=s_vis
    )

    inputs = model.student.adaptors(driving_input)
    adaptor_embeds = inputs["inputs"]
    adaptor_feats = model.student.forward_model(
        driving_input, adaptor_embeds, vis_emb=s_vis
    )

    # 取出预测的 route waypoints
    preds = model.student.adaptors.driving.get_predictions(adaptor_feats)
    pred_route = preds.get("route")            # [1, N_route, 2] ego 坐标系
    pred_speed_wps = preds.get("speed_wps")    # [1, N_wps, 2]

    # ---- 语言生成 ----
    _dtype = model.lang_llm.dtype
    vis_proj = model.vis_proj_to_lang(vision_embeds.detach().to(_dtype))
    adp_proj = model.adp_proj_to_lang(adaptor_feats.detach().to(_dtype))

    bos_id = model.lang_llm.tokenizer.bos_token_id
    if bos_id is not None:
        bos_embed = model.lang_llm.model.embed_tokens(
            torch.tensor([[bos_id]], device=adp_proj.device)
        )
        input_embeds = torch.cat([vis_proj, adp_proj, bos_embed], dim=1)
    else:
        input_embeds = torch.cat([vis_proj, adp_proj], dim=1)
    input_embeds = input_embeds.to(dtype=_dtype)

    sampled_tokens, _ = model.lang_llm.greedy_sample(
        input_embeds,
        eos_token_id=model.lang_llm.tokenizer.eos_token_id,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    texts = model.lang_llm.tokenizer.batch_decode(
        sampled_tokens, skip_special_tokens=True
    )

    return texts, pred_route, pred_speed_wps


def _get_camera_intrinsics(w, h, fov=110):
    focal = w / (2 * np.tan(fov * np.pi / 360))
    cu, cv = w / 2, h / 2
    K = np.array([[focal, 0, cu], [0, focal, cv], [0, 0, 1]], dtype=np.float32)
    return K


def _get_camera_extrinsics():
    E = np.eye(4, dtype=np.float32)
    E[0, 3] = -1.5
    E[1, 3] = 0.0
    E[2, 3] = 2.0
    return E


def build_driving_input(dump, i, device):
    """Convert a single crash dump frame to DrivingInput."""
    img_uint8 = dump["camera_images"][i]  # [3, H, W] uint8
    C, H, W = img_uint8.shape

    img = torch.from_numpy(img_uint8).float().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    img = img.to(device)

    speed = torch.tensor([[dump["vehicle_speed"][i]]], device=device, dtype=torch.float32)

    route = np.stack([dump["map_route"][i], dump["next_target_point"][i]])
    route = torch.from_numpy(route).float().unsqueeze(0).to(device)

    tgt = torch.from_numpy(dump["target_point"][i].copy()).float().unsqueeze(0).to(device)

    H_orig = int(np.ceil(H * 16 / (16 - 4.8)))  # 反推裁剪前原始高度
    cam_i = torch.from_numpy(_get_camera_intrinsics(W, H_orig)).float()
    cam_i = cam_i.unsqueeze(0).unsqueeze(0).to(device)

    cam_e = torch.from_numpy(_get_camera_extrinsics()).float()
    cam_e = cam_e.unsqueeze(0).unsqueeze(0).to(device)

    return DrivingInput(
        camera_images=img,
        image_sizes=None,
        camera_intrinsics=cam_i,
        camera_extrinsics=cam_e,
        vehicle_speed=speed,
        map_route=route,
        target_point=tgt,
    )


def main():
    if not STAGE2_CKPT or not os.path.exists(STAGE2_CKPT):
        print(f"Stage 2 checkpoint 不存在: {STAGE2_CKPT}", file=sys.stderr)
        sys.exit(1)
    if not CRASH_DUMP:
        print("请设置 CRASH_DUMP 为 crash dump .pt 文件路径", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(CRASH_DUMP):
        print(f"找不到 crash dump 文件: {CRASH_DUMP}", file=sys.stderr)
        sys.exit(1)

    config_dir = str(Path(__file__).resolve().parent / "config")
    overrides = ["experiment=distill_language"]
    if STAGE1_CKPT:
        overrides.append(f"model.stage1_ckpt={STAGE1_CKPT}")

    with initialize_config_dir(config_dir=config_dir, version_base="1.1"):
        cfg = compose(config_name="config", overrides=overrides)

    device = torch.device(DEVICE)

    print(f"Stage 2 checkpoint: {STAGE2_CKPT}")
    print(f"Config experiment: distill_language")
    print(f"Stage 1 checkpoint: {cfg.model.stage1_ckpt}")
    print(f"Device: {device}")

    model = _load_stage2_from_ckpt(STAGE2_CKPT, cfg, device)
    print("Model loaded successfully.")

    dump = torch.load(CRASH_DUMP, map_location="cpu", weights_only=False)
    T = dump["camera_images"].shape[0]
    print(f"Crash dump: {T} frames, image shape: {dump['camera_images'].shape[1:]}")

    out_dir = Path("crash_eval_output")
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i in range(T):
        img_chw = dump["camera_images"][i]                    # [3, H, W] uint8
        img_hwc = np.transpose(img_chw, (1, 2, 0))           # [H, W, 3] RGB
        step = dump["steps"][i] if isinstance(dump["steps"], list) else int(dump["steps"][i])
        img_file = img_dir / f"frame_{i:04d}_step{step}.jpg"

        driving_input = build_driving_input(dump, i, device)
        texts, pred_route, pred_speed_wps = generate_language_stage2(model, driving_input)

        _, H_crop, W = img_chw.shape
        H_orig = int(np.ceil(H_crop * 16 / (16 - 4.8)))  # 反推裁剪前原始高度
        K_np = np.asarray(get_camera_intrinsics(W, H_orig, 110))

        speed = dump["vehicle_speed"][i]
        lang_text = texts[0]

        # 文本换行
        font = ImageFont.truetype("/u/zhua/simlingo/venv/lib/python3.8/site-packages/imgaug/DejaVuSans.ttf", 18)
        line_h = 24
        char_w = font.getlength("A")  # 单字符像素宽度
        max_chars = int(W / char_w)
        wrapped = textwrap.wrap(lang_text, width=max_chars)

        # 信息面板
        panel_lines = [f"Speed: {speed:.1f} m/s  |  Step: {step}"] + wrapped
        panel_h = 16 + len(panel_lines) * line_h

        # 拼图：原图 + 下方黑色面板
        canvas = Image.new("RGB", (W, H_crop + panel_h), (30, 30, 30))
        canvas.paste(Image.fromarray(img_hwc), (0, 0))

        # 画 waypoints
        draw = ImageDraw.Draw(canvas)
        if pred_route is not None:
            for pt in project_points(pred_route[0].detach().cpu().float().numpy(), K_np):
                draw.ellipse((pt[0]-3, pt[1]-3, pt[0]+3, pt[1]+3), fill=(255, 0, 0))
        if pred_speed_wps is not None:
            for pt in project_points(pred_speed_wps[0].detach().cpu().float().numpy(), K_np):
                draw.ellipse((pt[0]-2, pt[1]-2, pt[0]+2, pt[1]+2), fill=(0, 255, 0))

        # 写 panel 文字
        y = H_crop + 8
        for line in panel_lines:
            draw.text((10, y), line, fill=(220, 220, 220), font=font)
            y += line_h

        canvas.save(img_file)

        results.append({"step": step, "text": texts[0], "image": str(img_file)})
        print(f"[{i+1}/{T}] step={step}: {texts[0]}", flush=True)

    out_file = out_dir / "crash_eval_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} results to {out_file}")
    print(f"Images saved to {img_dir}")


if __name__ == "__main__":
    main()
