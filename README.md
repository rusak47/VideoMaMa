# VideoMaMa Alpha Matting Pipeline (16 GB VRAM Edition)

Chunked MP4 wrapper and batch automation for **VideoMaMa** (`inference_onestep_folder.py`), converting binary SAM 3 segmentation masks into smooth, motion-blur-aware grayscale alpha mattes at native **`1280x720`** resolution on a **16 GB GPU**.

---

## Key Architecture & Memory Workarounds Applied

Running stock `inference_onestep_folder.py` on a 600-frame (`20s`) `1280x720` video triggers immediate CUDA OOM (`15.61 GiB` limit) for four reasons. The following patches were applied to `pipeline_svd_mask.py`, `inference_onestep_folder.py`, and `run3.py`:

1. **Chunked VAE Encoding & Decoding (`pipeline_svd_mask.py`):**
   * **Problem:** `_tensor_to_vae_latent` encoded all frames simultaneously (`5.27 GiB` spike), and `vae.decode` decoded 8 frames at once while keeping all decoded tensors on CUDA (`1.76 GiB` spike during `torch.cat`).
   * **Fix:** Patched `_tensor_to_vae_latent` to encode in **4-frame slices**, patched `vae.decode` to decode in **2-frame slices**, and moved each decoded slice immediately to CPU (`.float().cpu()`).
2. **Inter-Chunk VRAM Cache Cleanup (`inference_onestep_folder.py`):**
   * **Problem:** Batch processing leaked cached tensors between chunks, causing OOM on `chunk_0001` (`15.49 GiB` allocated).
   * **Fix:** Added explicit `del cond_frames, mask_frames, generated_frames`, `gc.collect()`, and `torch.cuda.empty_cache()` after every chunk.
3. **Chronological Frame Sorting & Exact Frame Count Trimming (`run3.py`):**
   * **Sorting Fix:** Each chunk folder outputs `frame_0000.png..frame_0015.png`. Sorting strictly by `p.name` caused a 16x fast-forward loop. Updated `encode_matte_mp4` to sort by `(p.parent.name, p.name)`.
   * **Trailing Padding Fix:** `inference_onestep_folder.py` pads partial trailing chunks (e.g., an 8-frame remainder at the end of a 600-frame segment) up to `--num_frames 16`, producing `608` frames instead of `600` and causing cumulative audio/video drift. Updated `encode_matte_mp4` to slice `pngs[:expected_frames]` so output frame counts match input videos 1:1.
4. **Precision Compatibility (`--precision fp16`):**
   * `transforms.ToPILImage()` throws `Got unsupported ScalarType BFloat16` on `bf16` CPU tensors unless cast with `.float()` or run with `--precision fp16`.

---

## Mask Pre-Processing & Anchor Hinting (`run3.py`)

`run3.py` processes raw binary SAM 3 masks before passing them to VideoMaMa:

* **Elliptical Dilation (`--dilate <px>`, default `3`):** Expands the binary mask boundary slightly so VideoMaMa can reconstruct soft hair, fingers, and motion blur. *(Tip: Use `--dilate 1` or `2` for fast-moving swords to avoid faint semi-transparent glow halos).*
* **Morphological Closing & Hole Filling (`--close <px>`, default `0`):** Bridges small gaps at wrists/props and fills enclosed interior holes (`cv2.MORPH_CLOSE` + `cv2.floodFill`).
* **Disconnected Blob Removal (`--keep-main-only`):** Drops isolated background islands not connected to the largest foreground silhouette or any positive anchor point.
* **Global Anchor Point Hints (`--anchor-points <json>` + `--frame-offset <N>`):**
  * Stamps positive anchor points (`label == 1`) as white trimap circles (`--anchor-radius 14`) across `±2` neighboring frames (`--anchor-spread 2`) to help VideoMaMa snap onto dropped extremities.
  * Stamps negative anchor points (`label == 0`) as black exclusion circles (`--neg-radius 20`) **after** dilation—automatically ignoring any negative point that overlaps another object's positive point within `anchor_radius + neg_radius` pixels.
  TODO - stamp only background object points (positive) as black exclusion circles.

### Single-Segment Command

```bash
python run3.py \
  --video ~/sam3-masker/input/video/seg_0_600.mp4 \
  --mask ~/sam3-masker/input/mask/sam3/mask_output2_20s_pt0.mp4 \
  --output ~/sam3-masker/output/vidmama_pt0.mp4 \
  --dilate 3 \
  --close 15 \
  --anchor-points ~/sam3-masker/input/tracking_prompts.json \
  --frame-offset 0 \
  --chunk_size 16 \
  --width 1280 \
  --height 720 \
  --precision fp16
```

```bash
#Test 1: Morphological Closing Only (--close 15) — closes interior clothing holes and bridges small gaps at wrists/props:bash
python run3.py \
  --video ~/Documents/sam3-masker/input/video/seg_0_600.mp4 \
  --mask ~/Documents/sam3-masker/input/mask/sam3/mask_output2_20s_pt0.mp4 \
  --output ~/Documents/sam3-masker/output/sam3_test01_close15_pt0.mp4 \
  --dilate 3 --close 15 --chunk_size 16 --precision fp16

#Test 2: Anchor Point Hints Only (--anchor-points) — stamps 14px circular trimap hints around your positive points (label == 1) on keyframes ±2 frames so VideoMaMa locks onto dropped props/hands:bash
##todo check for negative anchor points - only background should be assumed to avoid false negatives
python run3.py \
  --video ~/Documents/sam3-masker/input/video/seg_0_600.mp4 \
  --mask ~/Documents/sam3-masker/input/mask/sam3/mask_output2.mp4_20s_pt0.mp4 \
  --output ~/Documents/sam3-masker/output/sam3_test_anchors_pt0.mp4 \
  --dilate 3 --anchor-points ~/Documents/sam3-masker/input/tracking_prompts.json --anchor-radius 14 --anchor-spread 2 --chunk_size 16 --precision fp16


#Test 3: Both Combined (--close 15 --anchor-points ...) — once you see which setting produces the cleanest result, simply add --close 15 and/or --anchor-points to the python run.py command inside batch_videomama.sh.
```

---

## Automated Batch Processing (`batch_videomama.sh`)

Pairs `input/video/seg_*.mp4` with `input/mask/sam3/mask_output2_20s_pt*.mp4`, automatically extracts `--frame-offset` from the `seg_<START>_<END>.mp4` filename, skips already-rendered segments (safe resume), stitches all segments losslessly into `vidmama_full_merged.mp4`, and runs `check_frames.py` at completion.

```bash
# Preview paired files, offsets, and commands without running inference
bash ~/Documents/sam3-masker/VideoMaMa/batch_videomama.sh --dry-run

# Process only the first 2 segments to test settings
bash ~/Documents/sam3-masker/VideoMaMa/batch_videomama.sh --limit 2

# Process all remaining segments and merge
bash ~/Documents/sam3-masker/VideoMaMa/batch_videomama.sh
```

---

## Compositing & Object Removal in Kdenlive

### 1. Eliminating Faint Motion-Blur Glow on Fast Swords
If fast-moving props show a faint gray halo in the alpha matte, crush the bottom 15–20% of gray values back to pure black:
* **Via FFmpeg:**
  ```bash
  ffmpeg -y -i vidmama_full_merged.mp4 \
    -vf "lutyuv=y='clip((val-45)*255/(235-45),0,255)'" \
    -c:v libx264 -crf 14 -pix_fmt yuv420p vidmama_clean_edges.mp4
  ```
* **In Kdenlive:** Apply the **Levels** effect onto the matte and set **Input Black** to `40–55` and **Input White** to `235`.

### 2. Erasing the Tracked Person in Kdenlive
1. **Track V1 (Bottom):** Place your **clean background plate** (empty scene without the person).
2. **Track V2 (Middle):** Place your **original video** (`sample01-trimmed.mp4`).
3. Drag the **Shape Alpha** effect (under *Alpha, Mask and Keying*) onto the **original video clip on Track V2**:
   * **Resource:** Select **Custom file** and load `vidmama_full_merged.mp4`.
   * **Use Luma / Alpha:** Set to **Luma**.
   * **Invert:** Check **Invert** (makes the white person transparent so Track V1 shows through, while keeping the black background opaque).
   * **Softness:** Set to `0`.
