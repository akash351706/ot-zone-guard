#!/usr/bin/env bash
# Fetch the public data at the exact commits used in the paper. usage: fetch_data.sh DATA_DIR
set -euo pipefail
export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$1"
get() { git init -q "$1/$3"; git -C "$1/$3" fetch -q --depth 1 "https://github.com/$2" "$4"; git -C "$1/$3" checkout -q FETCH_HEAD; echo "$3 $4"; }
get "$1" icsdataset/hai hai 2a814cebc9a66b06c9e5cd545e2d72e65d383737
get "$1" camaramm/tennessee-eastman-challenge tennessee-eastman-challenge a641419365eb292ab4f98888cdcbd7fbfbca890b
