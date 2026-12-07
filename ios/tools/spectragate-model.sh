#!/bin/bash
# Puts SpectraGate, Spectra's own stem models, into the app bundle (an Xcode build phase): SpectraGateV11 for files
# and SpectraGateLive2a for the mic and other apps, the latter twice: as Core ML (compiled here from its package),
# which the app runs, and as ONNX, which it falls back to in a build without the package.
#
# The models are not in git: the repository is public and the models are not. train/tools/export_spectragate.py
# export_spectragate_live.py and export_spectragate_coreml.py write them, and they are kept in ~/stems-models
# (SPECTRAGATE_DIR overrides). Only the exact files the app was written against go in: their SHA-256s are
# Gate.sha256 (SpectraStems/gate/Gate.swift), LiveGate.sha256 and LiveGate.coreMLDigest (LiveGate.swift; a package
# is a folder, so its digest is of every file's shasum line, sorted). Without one the build goes on, and the app
# keeps StemgenRT (or ONNX Runtime) where that model would have worked.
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

# A Core ML package, compiled into the bundle as <name>.mlmodelc; again only when the pinned package changes.
compile() {
    local name="$1" digest="$2"
    local src="${SPECTRAGATE_DIR:-$HOME/stems-models}/$name.mlpackage"
    if [ ! -d "$src" ] || [ "$(cd "$src" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -d' ' -f1)" != "$digest" ]; then
        echo "warning: $name.mlpackage is not in ${SPECTRAGATE_DIR:-~/stems-models} (or is not the pinned package): this build runs $name on ONNX Runtime"
        return 0
    fi
    if [ -n "${TARGET_BUILD_DIR:-}" ]; then
        local dest="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
        local stamp="${DERIVED_FILE_DIR:-$TARGET_TEMP_DIR}/$name.coreml-digest"
        if [ ! -d "$dest/$name.mlmodelc" ] || [ "$(cat "$stamp" 2>/dev/null)" != "$digest" ]; then
            rm -rf "$dest/$name.mlmodelc"
            xcrun coremlcompiler compile "$src" "$dest" > /dev/null
            mkdir -p "$(dirname "$stamp")"
            echo "$digest" > "$stamp"
        fi
    else
        echo "$src"
    fi
}

copy SpectraGateV11 "24f6cc9026f0f95e8d53f88d603927dba0330066aeefc8c0ebcf9a1bb1c90105"
copy SpectraGateLive2a "fea7166da74bd05aff614ade7c55d10292f5b1b4d659fdde9d162beaa826a8c1"
compile SpectraGateLive2a "064a79f4ef171ce87d2f731c66b7ec32db053129ed0dc27d982c6dd6901de8d0"
