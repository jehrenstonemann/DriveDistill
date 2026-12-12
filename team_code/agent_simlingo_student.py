from __future__ import annotations

import json
import inspect
import os
import pathlib
import time
from collections import deque
from pathlib import Path

import carla
import cv2
import hydra
import numpy as np
import torch
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as UKF
from leaderboard.autoagents import autonomous_agent
from omegaconf import OmegaConf, open_dict
from PIL import Image, ImageDraw

import team_code.transfuser_utils as t_u
from scenario_logger import ScenarioLogger
from simlingo_base_training.utils.custom_types import DrivingInput as StudentDrivingInput
from simlingo_base_training.models.language_runtime import (
    LanguageRuntime,
    driving_and_language_forward,
)
from team_code.agent_simlingo import (
    LingoAgent,
    bicycle_model_forward,
    measurement_function_hx,
    measurement_mean,
    residual_measurement_h,
    residual_state_x,
    state_mean,
)
from team_code.config_simlingo import GlobalConfig
from team_code.nav_planner import LateralPIDController, RoutePlanner
from team_code.on_policy_rollout import ClosedLoopRolloutRecorder
from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics, get_rotation_matrix, project_points

try:
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
except ImportError:
    get_fp32_state_dict_from_zero_checkpoint = None


DEBUG = os.environ.get("SIMLINGO_DEBUG", "0").lower() in {"1", "true", "yes"}
HD_VIZ = os.environ.get("SIMLINGO_HD_VIZ", "0").lower() in {"1", "true", "yes"}
USE_UKF = True


def get_entry_point():
    return "SimlingoStudentAgent"


def _repo_distill_experiment_yaml() -> Path:
    """仓库里的 `distill_custom_timm.yaml` 已内联完整 `model:`，架构未改时与训练 merged 配置一致即可用。"""
    return Path(__file__).resolve().parent.parent / "simlingo_base_training" / "config" / "experiment" / "distill_custom_timm.yaml"


def _resolve_hydra_config(ckpt_path: str) -> Path:
    env_p = os.environ.get("SIMLINGO_BASE_HYDRA_CONFIG")
    if env_p and os.path.isfile(env_p):
        return Path(env_p)
    p = Path(ckpt_path).resolve()
    if p.is_file():
        p = p.parent
    candidates = [
        p.parent.parent / ".hydra" / "config.yaml",
        p / ".hydra" / "config.yaml",
        p.parent / ".hydra" / "config.yaml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    fb = _repo_distill_experiment_yaml()
    if fb.is_file():
        return fb
    raise FileNotFoundError(
        f"找不到 Hydra 配置。已尝试环境变量 SIMLINGO_BASE_HYDRA_CONFIG、checkpoint 旁 .hydra、"
        f"以及仓库默认 {fb}。"
    )


def _strip_module_prefix(state: dict) -> dict:
    if any(k.startswith("module.") for k in state):
        return {k[len("module.") :]: v for k, v in state.items()}
    return state


def _load_student_state_dict(ckpt_path: str) -> dict:
    """ckpt_path 可为 ZeRO 目录、或目录内的 pytorch_model.pt、或直接指向 .pt 文件。"""
    ckpt_path = os.path.abspath(ckpt_path)
    if os.path.isfile(ckpt_path):
        raw = torch.load(ckpt_path, map_location="cpu")
        state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    else:
        ckpt_dir = ckpt_path if os.path.isdir(ckpt_path) else os.path.dirname(ckpt_path)
        pytorch_fp = os.path.join(ckpt_dir, "pytorch_model.pt")
        if os.path.isfile(pytorch_fp):
            raw = torch.load(pytorch_fp, map_location="cpu")
            state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        else:
            if get_fp32_state_dict_from_zero_checkpoint is None:
                raise ImportError("需要 deepspeed 以从 ZeRO 目录加载权重，或先在该目录下生成 pytorch_model.pt")
            state = get_fp32_state_dict_from_zero_checkpoint(ckpt_dir)
    state = _strip_module_prefix(state)
    has_student = any(k.startswith("student.") for k in state)
    out = {}
    for k, v in state.items():
        if k.startswith(("teacher.", "vis_proj.", "query_proj.")):
            continue
        if has_student:
            if k.startswith("student."):
                out[k[len("student.") :]] = v
        else:
            out[k] = v
    return out


def _build_student_driving_model(cfg: OmegaConf, device: torch.device):
    mc = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=False))
    with open_dict(mc):
        mc._target_ = "simlingo_base_training.models.driving.DrivingModel"
        from simlingo_base_training.models.driving import DrivingModel
        allowed = set(inspect.signature(DrivingModel.__init__).parameters)
        for key in list(mc):
            if key != "_target_" and key not in allowed:
                del mc[key]
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = hydra.utils.instantiate(mc, _recursive_=True).to(device)
    torch.set_default_dtype(default_dtype)
    return model


class SimlingoStudentAgent(LingoAgent):
    """Student-only driving agent (CustomTimm + Llama tiny), distilled checkpoint."""

    def setup(self, path_to_conf_file, route_index=None):
        torch.cuda.empty_cache()
        self.track = autonomous_agent.Track.SENSORS
        if "+" in path_to_conf_file:
            self.config_path = path_to_conf_file.split("+")[0]
            self.save_path_root = path_to_conf_file.split("+")[1]
        else:
            self.config_path = path_to_conf_file
            self.save_path_root = route_index
        print(f"[SimlingoStudent] config (ckpt dir): {self.config_path}")
        self.step = -1
        self.initialized = False
        self.device = torch.device("cuda")
        self.config = GlobalConfig()

        self.last_command = -1
        self.last_command_tmp = -1
        self.user_command = None
        self.user_flag = None
        self.running = True
        self.custom_prompt = None

        self.route_path = os.environ.get("ROUTES", "")
        route_type = self.route_path.split("data/benchmarks/")[-1].split("/")[0]
        route_number = str(pathlib.Path(self.route_path).stem)

        self.speed_controller = t_u.PIDController(
            k_p=self.config.speed_kp,
            k_i=self.config.speed_ki,
            k_d=self.config.speed_kd,
            n=self.config.speed_n,
        )
        self.turn_controller = LateralPIDController(inference_mode=False)

        image_fps = 5
        image_history_length = 1
        self.image_buffer = deque(maxlen=image_fps * image_history_length)

        self.carla_frame_rate = 1.0 / 20.0
        self.data_save_freq = 5
        self.lidar_seq_len = 1
        self.logging_freq = 10
        self.logger_region_of_interest = 30.0
        self.dense_route_planner_min_distance = 1.0
        self.dense_route_planner_max_distance = 50.0
        self.log_route_planner_min_distance = 4.0
        self.route_planner_max_distance = 50.0
        self.route_planner_min_distance = 7.5

        hydra_yaml = _resolve_hydra_config(self.config_path)
        print(f"[SimlingoStudent] Hydra config: {hydra_yaml}")
        with open(hydra_yaml, "r", encoding="utf-8") as f:
            cfg = OmegaConf.load(f)
        self.cfg = cfg
        if OmegaConf.select(cfg, "data_module.use_global_img") is not None:
            self.cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img

        if self.config.eval_route_as == -1:
            ra = OmegaConf.select(cfg, "model.route_as")
            self.config.eval_route_as = ra if isinstance(ra, str) else "target_point"

        self.model = _build_student_driving_model(cfg, self.device)
        sd = _load_student_state_dict(self.config_path)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if missing:
            print(f"[SimlingoStudent] load_state_dict missing ({len(missing)}): {missing[:8]}…")
        if unexpected:
            print(f"[SimlingoStudent] load_state_dict unexpected ({len(unexpected)}): {unexpected[:8]}…")

        self.model.eval()
        self.language_runtime = None
        self.latest_commentary = None
        language_checkpoint = os.environ.get("SIMLINGO_LANGUAGE_CKPT", "").strip()
        if language_checkpoint:
            attention = os.environ.get("SIMLINGO_LANGUAGE_ATTENTION", "sdpa")
            self.language_runtime = LanguageRuntime.from_checkpoint(
                language_checkpoint,
                self.device,
                attention_implementation=attention,
            )
            self.language_max_new_tokens = int(
                os.environ.get("SIMLINGO_LANGUAGE_MAX_NEW_TOKENS", "20")
            )
            print(
                "[SimlingoStudent] Language commentary enabled: "
                f"{language_checkpoint} ({self.language_max_new_tokens} tokens)"
            )
        ckpt_name = Path(self.config_path).name
        self.iter = ckpt_name.replace("epoch=", "").replace(".ckpt", "") if "epoch=" in ckpt_name else ckpt_name
        self.session = "simlingo_student"

        self.T = 1
        self.stuck_detector = 0
        self.force_move = 0

        self.commands = deque(maxlen=2)
        self.commands.append(4)
        self.commands.append(4)
        self.target_point_prev = [1e5, 1e5, 1e5]

        if USE_UKF:
            self.points = MerweScaledSigmaPoints(n=4, alpha=0.00001, beta=2, kappa=0, subtract=residual_state_x)
            self.ukf = UKF(
                dim_x=4,
                dim_z=4,
                fx=bicycle_model_forward,
                hx=measurement_function_hx,
                dt=self.carla_frame_rate,
                points=self.points,
                x_mean_fn=state_mean,
                z_mean_fn=measurement_mean,
                residual_x=residual_state_x,
                residual_z=residual_measurement_h,
            )
            self.ukf.P = np.diag([0.5, 0.5, 0.000001, 0.000001])
            self.ukf.R = np.diag([0.5, 0.5, 0.000000000000001, 0.000000000000001])
            self.ukf.Q = np.diag([0.0001, 0.0001, 0.001, 0.001])
            self.filter_initialized = False
        self.state_log = deque(maxlen=max((self.lidar_seq_len * self.data_save_freq), 2))

        save_root = os.environ.get("SAVE_PATH") or ""
        self.save_path = save_root + str(self.save_path_root)

        if self.save_path is not None and route_index is not None:
            self.save_path = pathlib.Path(self.save_path) / route_index
            pathlib.Path(self.save_path).mkdir(parents=True, exist_ok=True)
            self.lon_logger = ScenarioLogger(
                save_path=self.save_path,
                route_index=route_index,
                logging_freq=self.logging_freq,
                log_only=True,
                route_only=False,
                roi=self.logger_region_of_interest,
            )

        self.debug_save_path = (
            str(self.save_path)
            + "/debug_viz"
            + f"/{self.session}/iter_{self.iter}/{route_type}/{route_number}_{time.strftime('%Y_%m_%d_%H_%M_%S')}"
        )
        Path(self.debug_save_path).mkdir(parents=True, exist_ok=True)
        self.save_path_metric = self.debug_save_path + "/metric"
        Path(self.save_path_metric).mkdir(parents=True, exist_ok=True)

        if DEBUG:
            self.save_path_img = self.debug_save_path + "/images"
            Path(self.save_path_img).mkdir(parents=True, exist_ok=True)

        self._student_driving_input = None
        self.on_policy_recorder = None
        on_policy_data_root = os.environ.get("SIMLINGO_ON_POLICY_DATA_ROOT")
        if on_policy_data_root:
            on_policy_run_id = os.environ.get("SIMLINGO_ON_POLICY_RUN_ID", f"student_{self.iter}")
            route_id = Path(self.route_path).stem
            self.on_policy_recorder = ClosedLoopRolloutRecorder(
                data_root=on_policy_data_root,
                run_id=on_policy_run_id,
                route_id=route_id,
                town=os.environ.get("TOWN", "TownOnPolicy"),
                priority_scale=float(os.environ.get("SIMLINGO_ON_POLICY_PRIORITY_SCALE", "2.0")),
                recovery_horizon=int(os.environ.get("SIMLINGO_ON_POLICY_RECOVERY_HORIZON", "10")),
            )
            print(f"[SimlingoStudent] Recording closed-loop rollout to {self.on_policy_recorder.route_dir}")

    @torch.inference_mode()
    def tick(self, input_data):
        rgb = []
        if HD_VIZ:
            self.hd_cam_for_viz = input_data["rgb_viz"][1][:, :, :3]

        for camera_pos in self.config.num_cameras:
            rgb_cam = "rgb_" + str(camera_pos)
            camera = input_data[rgb_cam][1][:, :, :3]
            if camera_pos == 0:
                self.camera_for_viz = camera.copy()
            _, compressed_image_i = cv2.imencode(".jpg", camera)
            camera = cv2.imdecode(compressed_image_i, cv2.IMREAD_UNCHANGED)
            rgb_pos = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
            rgb_pos = rgb_pos[: int(rgb_pos.shape[0] - (rgb_pos.shape[0] * 4.8) // 16), :, :]
            rgb_pos = np.transpose(rgb_pos, (2, 0, 1))
            rgb.append(rgb_pos)

        rgb = np.array(rgb)
        self.image_buffer.append(rgb)

        # stack_ncsa distill：`image_ff_cropped` == DataModule 里 image_ff（裁剪后 rgb），取前视 camera 0
        stu_chw = rgb[0].astype(np.float32)
        res_env = os.environ.get("SIMLINGO_STUDENT_IMG", "").strip()
        if res_env.isdigit() and int(res_env) > 0:
            s = int(res_env)
            stu_hwc = np.transpose(stu_chw, (1, 2, 0))
            stu_hwc = cv2.resize(stu_hwc, (s, s), interpolation=cv2.INTER_LINEAR)
            stu_chw = np.transpose(stu_hwc, (2, 0, 1)).astype(np.float32)
        processed_image = torch.from_numpy(stu_chw).contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
        processed_image = processed_image.to(self.device)
        _, Hs, Ws = stu_chw.shape

        cam_i = get_camera_intrinsics(Ws, Hs, 110).to(self.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        cam_e = get_camera_extrinsics().to(self.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        gps_pos = self._route_planner.convert_gps_to_carla(input_data["gps"][1])
        compass = t_u.preprocess_compass(input_data["imu"][1][-1])
        result = {"rgb": rgb, "compass": compass}
        speed = input_data["speed"][1]["speed"]

        if USE_UKF:
            if not self.filter_initialized:
                self.ukf.x = np.array([gps_pos[0], gps_pos[1], t_u.normalize_angle(compass), speed])
                self.filter_initialized = True
            self.ukf.predict(steer=self.control.steer, throttle=self.control.throttle, brake=self.control.brake)
            self.ukf.update(np.array([gps_pos[0], gps_pos[1], t_u.normalize_angle(compass), speed]))
            filtered_state = self.ukf.x
            self.state_log.append(filtered_state)
            result["gps"] = filtered_state[0:2]
        else:
            result["gps"] = np.array([gps_pos[0], gps_pos[1]])

        speed = round(input_data["speed"][1]["speed"], 1)
        waypoint_route = self._route_planner.run_step(np.append(result["gps"], gps_pos[2]))

        if len(waypoint_route) > 2:
            target_point, far_command = waypoint_route[1]
            next_target_point, next_far_command = waypoint_route[2]
        elif len(waypoint_route) > 1:
            target_point, far_command = waypoint_route[1]
            next_target_point, next_far_command = waypoint_route[1]
        else:
            target_point, far_command = waypoint_route[0]
            next_target_point, next_far_command = waypoint_route[0]

        if self.last_command_tmp != far_command:
            self.last_command = self.last_command_tmp
        self.last_command_tmp = far_command
        if (target_point != self.target_point_prev).all():
            self.target_point_prev = target_point
            self.commands.append(far_command.value)

        one_hot_command = t_u.command_to_one_hot(self.commands[-2])
        result["command"] = torch.from_numpy(one_hot_command[np.newaxis]).to(self.device, dtype=torch.float32)

        ego_target_point = t_u.inverse_conversion_2d(target_point[:2], result["gps"], result["compass"])
        ego_target_point_torch = torch.from_numpy(ego_target_point[np.newaxis]).to(self.device, dtype=torch.float32)
        ego_next_target_point = t_u.inverse_conversion_2d(next_target_point[:2], result["gps"], result["compass"])
        on_policy_route = [
            t_u.inverse_conversion_2d(route_point[:2], result["gps"], result["compass"]).tolist()
            for route_point, _ in list(waypoint_route)[:20]
        ]

        result["target_point"] = ego_target_point_torch
        self.target_points = None

        if self.config.eval_route_as in ("target_point", "target_point_command"):
            target_points = [ego_target_point, ego_next_target_point]
            self.target_points = target_points.copy()
            target_points_np = np.array(target_points)
            target_points_t = torch.from_numpy(target_points_np).to(self.device, dtype=torch.float32).unsqueeze(0)
            result["route"] = target_points_t
            prompt_tp = "Target waypoint: <TARGET_POINT><TARGET_POINT>."
        elif self.config.eval_route_as == "command":
            dist_to_command = int(np.linalg.norm(ego_target_point))
            map_command = {
                1: "go left at the next intersection",
                2: "go right at the next intersection",
                3: "go straight at the next intersection",
                4: "follow the road",
                5: "do a lane change to the left",
                6: "do a lane change to the right",
            }
            prompt_tp = f"Command: {map_command.get(far_command, 'follow the road')}."
        else:
            raise NotImplementedError(
                f"SimlingoStudentAgent 当前仅支持 eval_route_as 为 target_point / target_point_command / command，"
                f"收到 {self.config.eval_route_as}"
            )

        _dt = next(self.model.route_encoder.parameters()).dtype
        result["speed"] = torch.tensor([[speed]], device=self.device, dtype=_dt)

        self._student_driving_input = {
            "camera_images": processed_image,
            "image_sizes": None,
            "camera_intrinsics": cam_i,
            "camera_extrinsics": cam_e,
            "vehicle_speed": result["speed"],
            "map_route": result["route"].to(_dt),
            "target_point": result["target_point"].to(_dt),
        }

        result["on_policy_image_bgr"] = self.camera_for_viz.copy()
        result["on_policy_target_points"] = [ego_target_point.tolist(), ego_next_target_point.tolist()]
        result["on_policy_route"] = on_policy_route
        result["on_policy_command"] = int(getattr(far_command, "value", far_command))
        result["on_policy_next_command"] = int(getattr(next_far_command, "value", next_far_command))
        self.prompt_tp = prompt_tp
        self.prompt = prompt_tp
        return result

    @torch.no_grad()
    def run_step(self, input_data, timestamp, sensors=None):
        self.step += 1

        if not self.initialized:
            self._init()
            control = carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)
            self.control = control
            self.tick(input_data)
            return control

        tick_data = self.tick(input_data)

        model_input = StudentDrivingInput(**self._student_driving_input)
        if self.language_runtime is None:
            pred_speed_wps, pred_route = self.model(model_input)
        else:
            pred_speed_wps, pred_route, sampled = driving_and_language_forward(
                self.model,
                self.language_runtime,
                model_input,
                max_new_tokens=self.language_max_new_tokens,
            )
            self.latest_commentary = self.language_runtime.decode(sampled)[0]
        pred_speed_wps = pred_speed_wps.float() if pred_speed_wps is not None else None
        pred_route = pred_route.float() if pred_route is not None else None

        gt_velocity = tick_data["speed"].float()

        if DEBUG and self.step % 5 == 0:
            tvec = None
            rvec = None
            if HD_VIZ:
                self.camera_for_viz = self.hd_cam_for_viz
                tvec = np.array([[0.0, 3.5, 5.5]], np.float32)
                cam_rots = [0.0, -15.0, 0.0]
                rot_matrix = get_rotation_matrix(-cam_rots[0], -cam_rots[1], -cam_rots[2])
                rvec = cv2.Rodrigues(rot_matrix[:3, :3])[0].flatten()
            W = self.camera_for_viz.shape[1]
            H = self.camera_for_viz.shape[0]
            camera_intrinsics = np.asarray(get_camera_intrinsics(W, H, 110))
            self.camera_for_viz = cv2.cvtColor(self.camera_for_viz, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(self.camera_for_viz)
            draw = ImageDraw.Draw(image)
            if self.target_points is not None:
                target_point_img_coords = project_points(self.target_points, camera_intrinsics, tvec=tvec, rvec=rvec)
                for points_2d in target_point_img_coords:
                    draw.ellipse((points_2d[0] - 4, points_2d[1] - 4, points_2d[0] + 4, points_2d[1] + 4), fill=(0, 0, 255, 255))
            if pred_route is not None:
                pred_route_img_coords = project_points(pred_route[0].detach().cpu().numpy(), camera_intrinsics, tvec=tvec, rvec=rvec)
                for points_2d in pred_route_img_coords:
                    draw.ellipse((points_2d[0] - 3, points_2d[1] - 3, points_2d[0] + 3, points_2d[1] + 3), fill=(255, 0, 0, 255))
            if pred_speed_wps is not None:
                pred_speed_wps_img_coords = project_points(pred_speed_wps[0].detach().cpu().numpy(), camera_intrinsics, tvec=tvec, rvec=rvec)
                for points_2d in pred_speed_wps_img_coords:
                    draw.ellipse((points_2d[0] - 2, points_2d[1] - 2, points_2d[0] + 2, points_2d[1] + 2), fill=(0, 255, 0, 255))
            image.save(f"{self.save_path_img}/{self.step}.png")

        steer, throttle, brake = self.control_pid(pred_route, gt_velocity, pred_speed_wps)

        if gt_velocity.item() < 0.1:
            self.stuck_detector += 1
        else:
            self.stuck_detector = 0

        if self.stuck_detector > self.config.stuck_threshold:
            self.force_move = self.config.creep_duration

        if self.force_move > 0:
            throttle = max(self.config.creep_throttle, throttle)
            brake = False
            self.force_move -= 1
            print(f"force_move: {self.force_move}")

        control = carla.VehicleControl(steer=float(steer), throttle=float(throttle), brake=float(brake))

        if self.step < self.config.inital_frames_delay:
            self.control = carla.VehicleControl(0.0, 0.0, 1.0)
        else:
            self.control = control

        if self.on_policy_recorder is not None and self.step % self.config.data_save_freq == 0:
            self.on_policy_recorder.record(
                image_bgr=tick_data["on_policy_image_bgr"],
                position=tick_data["gps"],
                yaw=tick_data["compass"],
                speed=float(gt_velocity.item()),
                target_points=tick_data["on_policy_target_points"],
                route=tick_data["on_policy_route"],
                command=tick_data["on_policy_command"],
                next_command=tick_data["on_policy_next_command"],
                student_speed_waypoints=None if pred_speed_wps is None else pred_speed_wps[0].detach().cpu().numpy(),
                student_route=None if pred_route is None else pred_route[0].detach().cpu().numpy(),
                control={
                    "steer": float(self.control.steer),
                    "throttle": float(self.control.throttle),
                    "brake": float(self.control.brake),
                },
            )

        metric_info = self.get_metric_info()
        if self.latest_commentary is not None:
            metric_info["commentary"] = self.latest_commentary
        self.metric_info[self.step] = metric_info
        if self.save_path_metric is not None and self.step % 1 == 0:
            outfile = open(f"{self.save_path_metric}/metric_info.json", "w")
            json.dump(self.metric_info, outfile, indent=4)
            outfile.close()

        return control

    def destroy(self, results=None):
        if self.on_policy_recorder is not None:
            summary = self.on_policy_recorder.finalize()
            print(f"[SimlingoStudent] Closed-loop rollout finalized: {summary}")
        if getattr(self, "model", None) is not None:
            del self.model
        if getattr(self, "language_runtime", None) is not None:
            del self.language_runtime
        if getattr(self, "config", None) is not None:
            del self.config
