#!/usr/bin/env bash
set -euo pipefail

# --- Parse Arguments ---
DRY_RUN=false
LIMIT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=true
            shift
            ;;
        --limit|-l)
            LIMIT="${2:?Error: --limit requires a positive integer (e.g. --limit 2)}"
            shift 2
            ;;
        --limit=*)
            LIMIT="${1#*=}"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [--dry-run|-n] [--limit|-l <count>]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--dry-run|-n] [--limit|-l <count>]"
            exit 1
            ;;
    esac
done

# --- Paths ---
BASE_DIR="$HOME/Documents/sam3-masker"
VIDEOMAMA_DIR="$BASE_DIR/VideoMaMa"
INPUT_DIR="$BASE_DIR/input/video"
MASK_DIR="$BASE_DIR/input/mask/sam3"
OUTPUT_DIR="$BASE_DIR/output"
CHECK_SCRIPT="$BASE_DIR/check_frames.py"

# --- Processing Settings (A/B tunable) ---
DILATE=3
CLOSE=15                                           # Set to 0 to disable morphological closing
ANCHOR_JSON="$BASE_DIR/input/tracking_prompts.json" # Set to "" to disable anchor point hints
ANCHOR_RADIUS=14
ANCHOR_SPREAD=2
CHUNK_SIZE=16
WIDTH=1280
HEIGHT=720
PRECISION="fp16"

cd "$VIDEOMAMA_DIR"
if [ "$DRY_RUN" = false ]; then
    source .venv/bin/activate
else
    echo "[DRY RUN] No GPU inference or files will be written."
fi

mapfile -t VIDEOS < <(find "$INPUT_DIR" -maxdepth 1 -name "seg_*.mp4" | sort -V)
mapfile -t MASKS  < <(find "$MASK_DIR"  -maxdepth 1 -name "mask_output2_20s_pt*.mp4" | sort -V)

if [ "${#VIDEOS[@]}" -eq 0 ]; then
    echo "Error: No seg_*.mp4 files found in $INPUT_DIR"
    exit 1
fi

COUNT=$(( ${#VIDEOS[@]} < ${#MASKS[@]} ? ${#VIDEOS[@]} : ${#MASKS[@]} ))
if [ "$LIMIT" -gt 0 ] && [ "$LIMIT" -lt "$COUNT" ]; then
    COUNT="$LIMIT"
    echo "Limiting processing to first $COUNT segment(s)."
fi

CONCAT_LIST="$OUTPUT_DIR/vidmama_concat_list.txt"
if [ "$DRY_RUN" = false ]; then
    : > "$CONCAT_LIST"
fi

for (( i=0; i<COUNT; i++ )); do
    VID="${VIDEOS[$i]}"
    MSK="${MASKS[$i]}"
    OUT="$OUTPUT_DIR/vidmama_pt${i}.mp4"
    BASE_VID=$(basename "$VID")

    # Extract start frame from filename pattern seg_<START>_<END>.mp4 (fallback: i * 600)
    if [[ "$BASE_VID" =~ ^seg_([0-9]+)_[0-9]+\.mp4$ ]]; then
        OFFSET="${BASH_REMATCH[1]}"
    else
        OFFSET=$(( i * 600 ))
    fi

    EXTRA_ARGS=()
    if [ "$CLOSE" -gt 0 ]; then
        EXTRA_ARGS+=(--close "$CLOSE")
    fi
    if [ -n "$ANCHOR_JSON" ] && [ -f "$ANCHOR_JSON" ]; then
        EXTRA_ARGS+=(--anchor-points "$ANCHOR_JSON" --frame-offset "$OFFSET" --anchor-radius "$ANCHOR_RADIUS" --anchor-spread "$ANCHOR_SPREAD")
    fi

    echo "============================================================"
    echo "Segment $((i+1))/$COUNT (Global Frame Offset: $OFFSET):"
    echo "  Video : $BASE_VID"
    echo "  Mask  : $(basename "$MSK")"
    echo "  Output: $(basename "$OUT")"
    echo "============================================================"

    if [ -f "$OUT" ] && [ -s "$OUT" ]; then
        echo "[Skip] $OUT already exists and is non-empty."
    elif [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] Would execute:"
        echo "  python run3.py --video \"$VID\" --mask \"$MSK\" --output \"$OUT\" --dilate $DILATE ${EXTRA_ARGS[*]} --chunk_size $CHUNK_SIZE --width $WIDTH --height $HEIGHT --precision $PRECISION"
    else
        python run3.py \
            --video "$VID" \
            --mask "$MSK" \
            --output "$OUT" \
            --dilate "$DILATE" \
            "${EXTRA_ARGS[@]}" \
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
    echo "[DRY RUN] Would merge $COUNT segment(s) into: $FINAL_MERGED"
    echo "  ffmpeg -y -f concat -safe 0 -i \"$CONCAT_LIST\" -c copy \"$FINAL_MERGED\""
    echo "[DRY RUN] Would run frame checks on:"
    echo "  python3 \"$CHECK_SCRIPT\" \"$INPUT_DIR\""
    echo "  python3 \"$CHECK_SCRIPT\" \"$MASK_DIR\""
    echo "  python3 \"$CHECK_SCRIPT\" \"$OUTPUT_DIR\""
else
    echo "Merging $COUNT segment(s) into $FINAL_MERGED..."
    ffmpeg -y -f concat -safe 0 -i "$CONCAT_LIST" -c copy "$FINAL_MERGED"
    echo "Done! Refined alpha matte saved to: $FINAL_MERGED"

    echo ""
    echo "=== Frame Count Verification ==="
    if [ -f "$CHECK_SCRIPT" ]; then
        echo "--- Input Videos ($INPUT_DIR) ---"
        python3 "$CHECK_SCRIPT" "$INPUT_DIR"
        echo ""
        echo "--- Input Masks ($MASK_DIR) ---"
        python3 "$CHECK_SCRIPT" "$MASK_DIR"
        echo ""
        echo "--- VideoMaMa Output ($OUTPUT_DIR) ---"
        python3 "$CHECK_SCRIPT" "$OUTPUT_DIR"
    else
        echo "Warning: $CHECK_SCRIPT not found; skipping frame check."
    fi
fi
