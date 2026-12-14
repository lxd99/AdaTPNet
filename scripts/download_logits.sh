#!/usr/bin/env bash
# Download and unpack precomputed TPNet memory/embedding logits from GitHub Releases into dataset/.
# Usage:
#   bash scripts/download_logits.sh            # download all 4 datasets (~25.3 GB)
#   bash scripts/download_logits.sh tgbl-wiki  # download a single dataset
set -euo pipefail

REPO="${REPO:-lxd99/AdaTPNet}"
TAG="${TAG:-v1.0-logits}"
TARGET="${1:-all}"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

if [ "$TARGET" = "all" ]; then
    DATASETS=(tgbl-wiki tgbl-coin tgbl-comment tgbl-flight)
else
    DATASETS=("$TARGET")
fi

download_and_unpack() {
    local asset="$1"
    local url="${BASE_URL}/${asset}"
    echo "==> Downloading ${asset}..."
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 5 --retry-delay 5 "$url" | tar -xf -
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$url" | tar -xf -
    else
        echo "ERROR: curl or wget is required." >&2
        exit 1
    fi
}

for ds in "${DATASETS[@]}"; do
    case "$ds" in
        tgbl-wiki|tgbl-coin)
            for s in 0 1 2; do
                download_and_unpack "${ds}_seed${s}_logits.tar"
            done
            ;;
        tgbl-comment)
            for s in 0 1 2; do
                download_and_unpack "${ds}_seed${s}_core_logits.tar"
                download_and_unpack "${ds}_seed${s}_val100_logits.tar"
            done
            ;;
        tgbl-flight)
            for s in 0 1 2; do
                download_and_unpack "${ds}_seed${s}_ratio10_logits.tar"
                download_and_unpack "${ds}_seed${s}_test100_logits.tar"
                download_and_unpack "${ds}_seed${s}_val100_logits.tar"
            done
            ;;
        *)
            echo "Unknown dataset: $ds (expected: all, tgbl-wiki, tgbl-coin, tgbl-comment, tgbl-flight)" >&2
            exit 1
            ;;
    esac
done

echo "Done! Logits unpacked under dataset/."
