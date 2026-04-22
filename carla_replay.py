import os
import time
import json
import argparse
from pathlib import Path

import carla


def find_ego_vehicle(world):
    vehicles = world.get_actors().filter("vehicle.*")

    # Prefer common ego role names
    preferred_roles = ["hero", "ego", "autopilot"]
    for role in preferred_roles:
        for v in vehicles:
            if v.attributes.get("role_name", "") == role:
                return v

    # Fallback: first alive vehicle
    for v in vehicles:
        if v.is_alive:
            return v

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=12800)
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--start", type=float, default=0.0,
                        help="Replay start time in seconds.")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="Replay duration in seconds. 0 means until end.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fov", type=float, default=100.0)
    parser.add_argument("--camera-x", type=float, default=-6.0)
    parser.add_argument("--camera-y", type=float, default=0.0)
    parser.add_argument("--camera-z", type=float, default=2.5)
    parser.add_argument("--camera-pitch", type=float, default=-10.0)
    parser.add_argument("--attach-timeout", type=float, default=20.0,
                        help="Seconds to wait for ego vehicle after replay starts.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()

    print("Recorder info:")
    info = client.show_recorder_file_info(args.log_path, False)
    print(info)

    # Parse duration from info if user asked for full replay
    replay_duration = args.duration
    if replay_duration == 0.0:
        for line in info.splitlines():
            if line.startswith("Duration:"):
                # Example: "Duration: 17.9 seconds"
                replay_duration = float(line.split(":")[1].strip().split()[0])
                break

    if replay_duration == 0.0:
        raise RuntimeError("Could not determine replay duration from recorder info.")

    # Camera blueprint
    bp_lib = world.get_blueprint_library()
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(args.width))
    cam_bp.set_attribute("image_size_y", str(args.height))
    cam_bp.set_attribute("fov", str(args.fov))
    cam_bp.set_attribute("sensor_tick", "0.0")

    camera = None
    saved = {"count": 0, "frames": []}

    def on_image(image):
        filename = out_dir / f"{image.frame:06d}.png"
        image.save_to_disk(str(filename))
        saved["count"] += 1
        saved["frames"].append(
            {
                "frame": int(image.frame),
                "timestamp": float(image.timestamp),
                "file": filename.name,
            }
        )
        if saved["count"] % 20 == 0:
            print(f"Saved {saved['count']} images... latest={filename.name}")

    try:
        print(f"Current map before replay: {world.get_map().name}")
        print(f"Starting replay from {args.start:.2f}s for {replay_duration:.2f}s")
        client.replay_file(args.log_path, args.start, replay_duration, 0)
        time.sleep(8.0)
        world = client.get_world()
        print(f"Current map after replay: {world.get_map().name}")

        # Wait briefly for replay actors to appear
        ego = None
        deadline = time.time() + args.attach_timeout

        while time.time() < deadline:
            world = client.get_world()
            vehicles = world.get_actors().filter("vehicle.*")

            print(f"Found {len(vehicles)} vehicles")
            for i, v in enumerate(vehicles):
                if i >= 10:
                    break
                print(
                    f"  id={v.id}, type={v.type_id}, "
                    f"role={v.attributes.get('role_name', '')}"
                )

            ego = find_ego_vehicle(world)
            if ego is not None:
                break

            time.sleep(0.5)

        if ego is None:
            raise RuntimeError("Could not find any replayed vehicle to attach camera to.")

        print(
            "Attaching camera to actor "
            f"id={ego.id}, type={ego.type_id}, role={ego.attributes.get('role_name', '')!r}"
        )

        cam_tf = carla.Transform(
            carla.Location(x=args.camera_x, y=args.camera_y, z=args.camera_z),
            carla.Rotation(pitch=args.camera_pitch),
        )
        camera = world.spawn_actor(
            cam_bp,
            cam_tf,
            attach_to=ego,
            attachment_type=carla.AttachmentType.SpringArmGhost,
        )
        camera.listen(on_image)

        # Let replay finish plus a small buffer
        wait_time = replay_duration + 1.5
        print(f"Saving frames for ~{wait_time:.2f}s ...")
        time.sleep(wait_time)

    finally:
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
            try:
                camera.destroy()
            except Exception:
                pass

        manifest_path = out_dir / "frames_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(saved, f, indent=2)

        print(f"Done. Saved {saved['count']} images to {out_dir}")
        print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()