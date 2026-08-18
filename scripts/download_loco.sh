#!/usr/bin/env bash
set -euo pipefail

output_dir="${1:-dataset}"
download_url="${LOCO_DOWNLOAD_URL:-https://go.mytum.de/239870}"
split_url="https://raw.githubusercontent.com/tum-fml/loco/main/rgb"
annotations=(
    loco-all-v1.json
    loco-sub1-v1-val.json
    loco-sub2-v1-train.json
    loco-sub3-v1-train.json
    loco-sub4-v1-val.json
    loco-sub5-v1-train.json
)

# A dropped connection mid-transfer leaves whatever curl already received sitting
# in --output; curl does not delete a partial file on failure, and a plain -f
# existence check cannot tell a complete file from a truncated one. On this
# connection, every one of the 6 annotation files was once silently corrupted
# this way and still passed a bare existence check. is_valid_json actually
# parses the file, so a truncated download is correctly treated as missing.
is_valid_json() {
    python3 -c "import json, sys; json.load(open(sys.argv[1]))" "$1" >/dev/null 2>&1
}

annotations_ready=true
for annotation in "${annotations[@]}"; do
    if [[ ! -f "$output_dir/rgb/$annotation" ]] || ! is_valid_json "$output_dir/rgb/$annotation"; then
        annotations_ready=false
        break
    fi
done
# Images sit at varying depths: subset-1 holds them directly, the others nest them several
# directories down, so the search cannot be depth-limited.
image_file="$(find "$output_dir" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -print -quit 2>/dev/null || true)"
images_ready=false
[[ -n "$image_file" ]] && images_ready=true

if [[ "$annotations_ready" == true && "$images_ready" == true ]]; then
    printf 'LOCO is already available at %s\n' "$output_dir"
    exit 0
fi

# ---------------------------------------------------------------------------
# Download and extract images, unless a prior run already placed them.
# ---------------------------------------------------------------------------
# Checked independently of annotations_ready: the two used to be gated behind
# one combined flag, so if the ~733 MiB image archive finished but the small
# per-file annotation downloads below failed afterward (a real thing that
# happened on this connection), every retry re-downloaded the entire archive
# again just to retry a few tiny JSON files, wasting the one part of the job
# that had already succeeded.
if [[ "$images_ready" == false ]]; then
    temporary_dir="$(mktemp -d)"
    trap 'rm -rf "$temporary_dir"' EXIT
    extract_dir="$temporary_dir/extracted"

    # The archive download is kept outside the auto-deleted temporary_dir, in a
    # stable, resumable cache under output_dir (already gitignored). The 733 MiB
    # archive has repeatedly failed mid-transfer over an unstable connection
    # (timeouts, and once an "HTTP/2 stream was not closed cleanly" protocol
    # error); --http1.1 avoids that class of error, and --continue-at - resumes
    # from wherever a prior attempt left off instead of restarting from zero.
    download_cache_dir="$output_dir/.download-cache"
    mkdir -p "$download_cache_dir"
    archive_path="$download_cache_dir/loco.zip"

    printf 'Downloading LOCO images (%.1f MiB)...\n' "$(curl -sI "$download_url" 2>/dev/null | grep -i content-length | tr -d '\r' | awk '{printf "%.1f", $2/1024/1024}')"
    curl --fail --location --http1.1 --continue-at - --retry 5 --retry-delay 5 \
        "$download_url" --output "$archive_path"

    mkdir -p "$extract_dir"

    # Detect archive format and extract accordingly
    archive_type="$(file -b --mime-type "$archive_path")"
    case "$archive_type" in
        application/zip)
            unzip -q "$archive_path" -d "$extract_dir" ;;
        application/gzip|application/x-tar)
            tar xf "$archive_path" -C "$extract_dir" ;;
        application/x-bzip2)
            tar xjf "$archive_path" -C "$extract_dir" ;;
        *)
            printf 'Unsupported archive format: %s\n' "$archive_type" >&2
            exit 1
    esac

    # The archive root contains a "dataset/" directory with five subset directories:
    #   dataset/subset-{1..5}/
    # Extract directly into output_dir so the result is output_dir/subset-{1..5}/.
    cp -a "$extract_dir"/dataset/. "$output_dir/"
    # Extraction succeeded, so the cached archive is no longer needed.
    rm -rf "$download_cache_dir"
else
    printf 'LOCO images already present at %s, skipping the image archive download.\n' "$output_dir"
fi

# ---------------------------------------------------------------------------
# Download COCO annotations from GitHub
# ---------------------------------------------------------------------------
mkdir -p "$output_dir/rgb"
for annotation in "${annotations[@]}"; do
    annotation_path="$output_dir/rgb/$annotation"
    if [[ -f "$annotation_path" ]] && ! is_valid_json "$annotation_path"; then
        # A leftover truncated file from an earlier failed attempt: remove it
        # so the download below actually runs instead of being skipped.
        rm -f "$annotation_path"
    fi
    if [[ ! -f "$annotation_path" ]]; then
        curl --fail --location --retry 3 \
            "$split_url/$annotation" \
            --output "$annotation_path"
        if ! is_valid_json "$annotation_path"; then
            printf 'Downloaded %s but it is not valid JSON (likely a dropped connection); will retry on next run\n' "$annotation" >&2
            rm -f "$annotation_path"
        fi
    fi
done

# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------
for annotation in "${annotations[@]}"; do
    annotation_path="$output_dir/rgb/$annotation"
    if [[ ! -f "$annotation_path" ]] || ! is_valid_json "$annotation_path"; then
        printf 'LOCO annotation %s could not be downloaded\n' "$annotation" >&2
        exit 1
    fi
done

image_count="$(find "$output_dir" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)"
printf 'LOCO is ready at %s (%d images, %d annotation files)\n' "$output_dir" "$image_count" "${#annotations[@]}"
