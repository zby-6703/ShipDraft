#!/usr/bin/env bash
# Fine-tune the default perception model using the public dataset.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
public=./data/public_reading_multitask_original
if [[ ! -d "$public" && -d "$HOME/data/public_reading_multitask_original" ]]; then
  public="$HOME/data/public_reading_multitask_original"
fi
exec conda run -n draftformer --no-capture-output python -u -m draft_bench \
  --public "$public" --output ./output/draft_perception "$@"
