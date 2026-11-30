import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2


def extract_and_dilate_chunks(
    video_path: str, mask_path: str, work_dir: Path, dilate_px: int, chunk_size: int
):
    cap_v = cv2.VideoCapture(video_path)
    cap_m = cv2.VideoCapture(mask_path)

    fps = cap_v.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT))

    kernel = None
    if dilate_px > 0:
        k_size = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))

    idx = 0
    while True:
        ret_v, frame_v = cap_v.read()
        ret_m, frame_m = cap_m.read()
        if not ret_v or not ret_m:
            break

        chunk_idx = idx // chunk_size
        chunk_name = f"chunk_{chunk_idx:04d}"
        img_dir = work_dir / "images" / chunk_name
        msk_dir = work_dir / "masks" / chunk_name
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        if frame_m.shape[:2] != frame_v.shape[:2]:
            frame_m = cv2.resize(
                frame_m, (width, height), interpolation=cv2.INTER_NEAREST
            )
        gray_m = cv2.cvtColor(frame_m, cv2.COLOR_BGR2GRAY) if frame_m.ndim == 3 else frame_m
        _, bin_m = cv2.threshold(gray_m, 127, 255, cv2.THRESH_BINARY)

        if kernel is not None:
            bin_m = cv2.dilate(bin_m, kernel, iterations=1)

        cv2.imwrite(str(img_dir / f"{idx:05d}.png"), frame_v)
        cv2.imwrite(str(msk_dir / f"{idx:05d}.png"), bin_m)
        idx += 1

    cap_v.release()
    cap_m.release()
    num_chunks = (idx + chunk_size - 1) // chunk_size
    print(f"[Wrapper] Prepared {idx} frames ({width}x{height}) in {num_chunks} chunks ({chunk_size} frames/chunk, dilated {dilate_px}px).")
    return fps, width, height, idx


def encode_matte_mp4(out_frames_dir: Path, output_mp4: str, fps: float):
    pngs = sorted(out_frames_dir.rglob("*.png"), key=lambda p: (p.parent.name, p.name))
    if not pngs:
        raise RuntimeError(f"No output PNG frames found in {out_frames_dir}")

    flat_dir = out_frames_dir.parent / "flat_seq"
    flat_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(pngs):
        os.symlink(p, flat_dir / f"{i:05d}.png")

    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(flat_dir / "%05d.png"),
        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
        output_mp4
    ]
    subprocess.run(cmd, check=True)
    print(f"[Wrapper] Saved final alpha matte video to: {output_mp4}")


def main():
    parser = argparse.ArgumentParser(description="Chunked MP4 + Mask wrapper for VideoMaMa")
    parser.add_argument("--video", required=True, help="Path to input RGB .mp4")
    parser.add_argument("--mask", required=True, help="Path to input B&W SAM3 mask .mp4")
    parser.add_argument("--output", required=True, help="Path to output grayscale matte .mp4")
    parser.add_argument("--dilate", type=int, default=3, help="Elliptical dilation radius in pixels (default: 3)")
    parser.add_argument("--chunk_size", type=int, default=16, help="Frames per GPU batch (default: 16)")
    parser.add_argument("--width", type=int, default=960, help="Processing width (default: 960)")
    parser.add_argument("--height", type=int, default=544, help="Processing height (default: 544)")
    parser.add_argument("--precision", default="bf16", choices=["no", "fp16", "bf16"], help="Mixed precision (default: bf16)")
    parser.add_argument("--base_model", default="checkpoints/stable-video-diffusion-img2vid-xt")
    parser.add_argument("--unet_ckpt", default="checkpoints/VideoMaMa")
    args = parser.parse_args()

    work_dir = Path(tempfile.mkdtemp(prefix="videomama_work_"))
    try:
        fps, width, height, count = extract_and_dilate_chunks(
            args.video, args.mask, work_dir, args.dilate, args.chunk_size
        )
        if count == 0:
            raise RuntimeError("Zero overlapping frames found between video and mask.")

        out_dir = work_dir / "output"
        env = os.environ.copy()
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

        infer_cmd = [
            sys.executable, "inference_onestep_folder.py",
            "--base_model_path", args.base_model,
            "--unet_checkpoint_path", args.unet_ckpt,
            "--image_root_path", str(work_dir / "images"),
            "--mask_root_path", str(work_dir / "masks"),
            "--output_dir", str(out_dir),
            "--num_frames", str(args.chunk_size),
            "--width", str(args.width),
            "--height", str(args.height),
            "--mixed_precision", args.precision,
            "--keep_aspect_ratio",
        ]
        subprocess.run(infer_cmd, check=True, env=env)
        encode_matte_mp4(out_dir, args.output, fps)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
