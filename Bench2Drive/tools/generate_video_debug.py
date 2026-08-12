"""
Generate a video from DEBUG=True eval images.
Usage:
    python tools/generate_video_debug.py --img_dir <path_to_images_folder> --output <output.mp4> [--fps 5]
"""
import argparse
import os
import re
import cv2


def _extract_num(filename):
    nums = re.findall(r'\d+', filename)
    return int(nums[-1]) if nums else 0


def create_video(img_dir, output, fps):
    images = sorted(os.listdir(img_dir), key=_extract_num)
    if not images:
        print(f"No images found in {img_dir}")
        return

    frame = cv2.imread(os.path.join(img_dir, images[0]))
    h, w = frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output, fourcc, fps, (w, h))

    for img_name in images:
        img = cv2.imread(os.path.join(img_dir, img_name))
        video.write(img)

    video.release()
    print(f"Done: {len(images)} frames -> {output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', required=True, help='Path to images folder (debug_viz/.../images)')
    parser.add_argument('--output', required=True, help='Output video path (.mp4)')
    parser.add_argument('--fps', type=int, default=5)
    args = parser.parse_args()

    create_video(args.img_dir, args.output, args.fps)
