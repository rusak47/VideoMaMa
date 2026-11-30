#!/usr/bin/env bash
set -euo pipefail

# --- Parse Arguments ---
DRY_RUN=false
for arg in "$@"; do
    case "$arg" in
        --dry-run|-n)
            DRY_RUN=true
            ;;
        --help|-h)
            echo "Usage: $0 [--dry-run|-n]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage: $0 [--dry-run|-n]"
            exit 1
            ;;
    esac
done

# --- Paths ---
VIDEOMAMA_DIR="~/Documents/sam3-masker/VideoMaMa"
INPUT_DIR="~/Documents/sam3-masker/input/video"
MASK_DIR="~/Documents/sam3-masker/input/mask/sam3"
OUTPUT_DIR="~/Documents/sam3-masker/output"

# --- Processing Settings ---
DILATE=3
CHUNK_SIZE=16
WIDTH=1280
HEIGHT=720
PRECISION="bf16"

cd "$VIDEOMAMA_DIR"
if [ "$DRY_RUN" = false ]; then
    source .venv/bin/activate
else
    echo "[DRY RUN] No GPU inference or files will be written."
fi

# Gather sorted lists of video segments and mask segments
mapfile -t VIDEOS < <(find "$INPUT_DIR" -maxdepth 1 -name "seg_*.mp4" | sort -V)
mapfile -t MASKS  < <(find "$MASK_DIR"  -maxdepth 1 -name "mask_output2.mp4_20s_pt*.mp4" | sort -V)

if [ "${#VIDEOS[@]}" -eq 0 ]; then
    echo "Error: No seg_*.mp4 files found in $INPUT_DIR"
    exit 1
fi

if [ "${#VIDEOS[@]}" -ne "${#MASKS[@]}" ]; then
    echo "Warning: Found ${#VIDEOS[@]} video segments and ${#MASKS[@]} mask segments."
    echo "Pairing in sorted order up to the shorter list..."
fi

COUNT=$(( ${#VIDEOS[@]} < ${#MASKS[@]} ? ${#VIDEOS[@]} : ${#MASKS[@]} ))
CONCAT_LIST="$OUTPUT_DIR/vidmama_concat_list.txt"
if [ "$DRY_RUN" = false ]; then
    : > "$CONCAT_LIST"
fi

for (( i=0; i<COUNT; i++ )); do
    VID="${VIDEOS[$i]}"
    MSK="${MASKS[$i]}"
    OUT="$OUTPUT_DIR/vidmama_pt${i}.mp4"

    echo "============================================================"
    echo "Segment $((i+1))/$COUNT:"
    echo "  Video : $(basename "$VID")"
    echo "  Mask  : $(basename "$MSK")"
    echo "  Output: $(basename "$OUT")"
    echo "============================================================"

    if [ -f "$OUT" ] && [ -s "$OUT" ]; then
        echo "[Skip] $OUT already exists and is non-empty."
    elif [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] Would execute:"
        echo "  python run.py --video \"$VID\" --mask \"$MSK\" --output \"$OUT\" --dilate $DILATE --chunk_size $CHUNK_SIZE --width $WIDTH --height $HEIGHT --precision $PRECISION"
    else
        python run.py \
            --video "$VID" \
            --mask "$MSK" \
            --output "$OUT" \
            --dilate "$DILATE" \
            --chunk_size "$CHUNK_SIZE" \
            --width "$WIDTH" \
            --height "$HEIGHT" \
            --precision "$PRECISION"
    fi

    if [ "$DRY_RUN" = false ]; then
        echo "file '$OUT'" >> "$CONCAT_LIST"
    fi
done

FINAL_MERGED="$OUTPUT_DIR/vidmama_full_merged.mp4"
echo "============================================================"
if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Would merge $COUNT segments into: $FINAL_MERGED"
    echo "  ffmpeg -y -f concat -safe 0 -i \"$CONCAT_LIST\" -c copy \"$FINAL_MERGED\""
else
    echo "Merging all $COUNT segments into $FINAL_MERGED..."
    ffmpeg -y -f concat -safe 0 -i "$CONCAT_LIST" -c copy "$FINAL_MERGED"
    echo "Done! Full refined alpha matte saved to: $FINAL_MERGED"
fi
