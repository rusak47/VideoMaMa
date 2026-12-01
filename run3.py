import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np


def load_anchor_hints(
    json_path: str, total_frames: int, frame_offset: int = 0, spread: int = 2
) -> dict[int, dict[str, list[tuple[float, float]]]]:
    """Parses normalized positive (label == 1) and negative (label == 0) anchor points."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frame_hints: dict[int, dict[str, list[tuple[float, float]]]] = {}
    frames_dict = data.get("frames", {})

    for frame_str, objs in frames_dict.items():
        local_base_idx = int(frame_str) - frame_offset
        pos_pts = []
        neg_pts = []
        for _obj_id, obj_data in objs.items():
            pts = obj_data.get("points", [])
            labels = obj_data.get("labels", [])
            for pt, lbl in zip(pts, labels):
                if len(pt) >= 2:
                    coord = (float(pt[0]), float(pt[1]))
                    if lbl == 1:
                        pos_pts.append(coord)
                    elif lbl == 0:
                        neg_pts.append(coord)

        if not pos_pts and not neg_pts:
            continue

        for offset in range(-spread, spread + 1):
            target_idx = local_base_idx + offset
            if 0 <= target_idx < total_frames:
                entry = frame_hints.setdefault(target_idx, {"pos": [], "neg": []})
                entry["pos"].extend(pos_pts)
                entry["neg"].extend(neg_pts)

    return frame_hints


def fill_interior_holes(mask_bin: np.ndarray) -> np.ndarray:
    """Fills enclosed black holes inside white foreground regions."""
    h, w = mask_bin.shape
    flood = mask_bin.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask_bin, holes)


def filter_disconnected_blobs(mask_bin: np.ndarray, pos_pixels: list[tuple[int, int]]) -> np.ndarray:
    """Keeps the largest foreground component and any component touched by a positive anchor point."""
    num_labels, labels_img, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    if num_labels <= 2:
        return mask_bin

    # Label 0 is background; find the largest foreground component
    fg_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(fg_areas)) + 1
    keep_labels = {largest_label}

    # Also keep any separate component (e.g., detached prop/hand) containing a positive anchor point
    h, w = mask_bin.shape
    for px, py in pos_pixels:
        if 0 <= px < w and 0 <= py < h:
            lbl = int(labels_img[py, px])
            if lbl > 0:
                keep_labels.add(lbl)

    cleaned = np.zeros_like(mask_bin)
    for lbl in keep_labels:
        cleaned[labels_img == lbl] = 255
    return cleaned


def extract_and_process_chunks(
    video_path: str,
    mask_path: str,
    work_dir: Path,
    dilate_px: int,
    close_px: int,
    keep_main_only: bool,
    anchor_json: str | None,
    frame_offset: int,
    anchor_radius: int,
    neg_radius: int,
    anchor_spread: int,
    chunk_size: int,
):
    cap_v = cv2.VideoCapture(video_path)
    cap_m = cv2.VideoCapture(mask_path)

    fps = cap_v.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_est = int(cap_v.get(cv2.CAP_PROP_FRAME_COUNT)) or 100000

    anchor_hints = {}
    if anchor_json:
        anchor_hints = load_anchor_hints(
            anchor_json, total_est, frame_offset=frame_offset, spread=anchor_spread
        )
        print(
            f"[Wrapper] Loaded pos/neg anchor hints covering {len(anchor_hints)} local frames "
            f"(offset={frame_offset}, pos_r={anchor_radius}px, neg_r={neg_radius}px, spread=+/-{anchor_spread})."
        )

    close_kernel = None
    if close_px > 0:
        ck = close_px * 2 + 1
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))

    dilate_kernel = None
    if dilate_px > 0:
        dk = dilate_px * 2 + 1
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))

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
            frame_m = cv2.resize(frame_m, (width, height), interpolation=cv2.INTER_NEAREST)

        gray_m = cv2.cvtColor(frame_m, cv2.COLOR_BGR2GRAY) if frame_m.ndim == 3 else frame_m
        _, bin_m = cv2.threshold(gray_m, 127, 255, cv2.THRESH_BINARY)

        pos_pixels = []
        neg_pixels = []
        if idx in anchor_hints:
            pos_pixels = [(int(round(nx * width)), int(round(ny * height))) for nx, ny in anchor_hints[idx]["pos"]]
            neg_pixels = [(int(round(nx * width)), int(round(ny * height))) for nx, ny in anchor_hints[idx]["neg"]]

        # Filter out negative points that overlap any object's positive points on this frame
        safe_neg_pixels = []
        min_safe_dist_sq = (anchor_radius + neg_radius) ** 2
        for nx_px, ny_px in neg_pixels:
            overlaps_pos = any(
                (nx_px - px) ** 2 + (ny_px - py) ** 2 <= min_safe_dist_sq
                for px, py in pos_pixels
            )
            if not overlaps_pos:
                safe_neg_pixels.append((nx_px, ny_px))

        # 1. Stamp positive anchor circles (label == 1)
        for px, py in pos_pixels:
            cv2.circle(bin_m, (px, py), anchor_radius, 255, thickness=-1)

        # 2. Morphological closing + hole filling
        if close_kernel is not None:
            bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, close_kernel, iterations=1)
            bin_m = fill_interior_holes(bin_m)

        # 3. Remove disconnected background islands (if enabled)
        if keep_main_only:
            bin_m = filter_disconnected_blobs(bin_m, pos_pixels)

        # 4. Elliptical dilation margin for VideoMaMa motion blur
        if dilate_kernel is not None:
            bin_m = cv2.dilate(bin_m, dilate_kernel, iterations=1)

        # 5. Stamp non-overlapping negative anchor circles (label == 0), then re-assert positive points
        for px, py in safe_neg_pixels:
            cv2.circle(bin_m, (px, py), neg_radius, 0, thickness=-1)
        for px, py in pos_pixels:
            cv2.circle(bin_m, (px, py), anchor_radius, 255, thickness=-1)

        cv2.imwrite(str(img_dir / f"{idx:05d}.png"), frame_v)
        cv2.imwrite(str(msk_dir / f"{idx:05d}.png"), bin_m)
        idx += 1

    cap_v.release()
    cap_m.release()
    num_chunks = (idx + chunk_size - 1) // chunk_size
    print(f"[Wrapper] Prepared {idx} frames ({width}x{height}) in {num_chunks} chunks.")
    return fps, idx


def encode_matte_mp4(out_frames_dir: Path, output_mp4: str, fps: float, expected_frames: int | None = None):
    pngs = sorted(out_frames_dir.rglob("*.png"), key=lambda p: (p.parent.name, p.name))
    if not pngs:
        raise RuntimeError(f"No output PNG frames found in {out_frames_dir}")
    if expected_frames is not None:
        pngs = pngs[:expected_frames]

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
    parser.add_argument("--close", type=int, default=0, help="Morphological closing radius in pixels (default: 0 = disabled)")
    parser.add_argument("--keep-main-only", action="store_true", help="Drop disconnected background blobs not touching main person or positive anchors")
    parser.add_argument("--anchor-points", default=None, help="Path to JSON file with normalized global anchor points")
    parser.add_argument("--frame-offset", type=int, default=0, help="Global starting frame number of this segment (default: 0)")
    parser.add_argument("--anchor-radius", type=int, default=14, help="Radius in pixels for positive (label=1) anchor hints (default: 14)")
    parser.add_argument("--neg-radius", type=int, default=20, help="Radius in pixels for negative (label=0) exclusion circles (default: 20)")
    parser.add_argument("--anchor-spread", type=int, default=2, help="Number of +/- neighboring frames to apply anchor hints (default: 2)")
    parser.add_argument("--chunk_size", type=int, default=16, help="Frames per GPU batch (default: 16)")
    parser.add_argument("--width", type=int, default=1280, help="Processing width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Processing height (default: 720)")
    parser.add_argument("--precision", default="bf16", choices=["no", "fp16", "bf16"], help="Mixed precision (default: bf16)")
    parser.add_argument("--base_model", default="checkpoints/stable-video-diffusion-img2vid-xt")
    parser.add_argument("--unet_ckpt", default="checkpoints/VideoMaMa")
    args = parser.parse_args()

    work_dir = Path(tempfile.mkdtemp(prefix="videomama_work_"))
    try:
        fps, count = extract_and_process_chunks(
            args.video,
            args.mask,
            work_dir,
            args.dilate,
            args.close,
            args.keep_main_only,
            args.anchor_points,
            args.frame_offset,
            args.anchor_radius,
            args.neg_radius,
            args.anchor_spread,
            args.chunk_size,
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
        encode_matte_mp4(out_dir, args.output, fps, expected_frames=count)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    main()

