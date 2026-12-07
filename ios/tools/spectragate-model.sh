#!/bin/bash
# Puts SpectraGate, Spectra's own stem models, into the app bundle (an Xcode build phase): SpectraGateV11 for files
# and SpectraGateLive2a for the mic and other apps.
#
# The models are not in git: the repository is public and the models are not. train/tools/export_spectragate.py
# and export_spectragate_live.py write them, and they are kept in ~/stems-models (SPECTRAGATE_DIR overrides). Only
# the exact files the app was written against go in: their SHA-256s are Gate.sha256 (SpectraStems/gate/Gate.swift)
# and LiveGate.sha256 (LiveGate.swift). Without one the build goes on, and the app keeps StemgenRT where that
# model would have worked.
set -euo pipefail

copy() {
    local name="$1" sha="$2"
    local src="${SPECTRAGATE_DIR:-$HOME/stems-models}/$name.onnx"
    if [ ! -f "$src" ] || [ "$(shasum -a 256 "$src" | cut -d' ' -f1)" != "$sha" ]; then
        echo "warning: $name is not in ${SPECTRAGATE_DIR:-~/stems-models} (or is not the pinned file): this build has no $name"
        return 0
    fi
    if [ -n "${TARGET_BUILD_DIR:-}" ]; then
        local dest="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/$name.onnx"
        if ! cmp -s "$src" "$dest" 2>/dev/null; then cp "$src" "$dest"; fi
    else
        echo "$src"
    fi
}

copy SpectraGateV11 "24f6cc9026f0f95e8d53f88d603927dba0330066aeefc8c0ebcf9a1bb1c90105"
copy SpectraGateLive2a "fea7166da74bd05aff614ade7c55d10292f5b1b4d659fdde9d162beaa826a8c1"
