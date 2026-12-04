#!/bin/bash
# Puts SpectraGate, Spectra's own stem model, into the app bundle (an Xcode build phase).
#
# The model is not in git: the repository is public and the model is not. train/tools/export_spectragate.py
# writes it, and it is kept in ~/stems-models (SPECTRAGATE_DIR overrides). Only the exact file the app was
# written against goes in: its SHA-256 is Gate.sha256 in SpectraStems/gate/Gate.swift. Without it the build
# goes on, and the app keeps the live model for files too.
set -euo pipefail

NAME="SpectraGateV11"
SHA="24f6cc9026f0f95e8d53f88d603927dba0330066aeefc8c0ebcf9a1bb1c90105"
SRC="${SPECTRAGATE_DIR:-$HOME/stems-models}/$NAME.onnx"

if [ ! -f "$SRC" ] || [ "$(shasum -a 256 "$SRC" | cut -d' ' -f1)" != "$SHA" ]; then
    echo "warning: $NAME is not in ${SPECTRAGATE_DIR:-~/stems-models} (or is not the pinned file): this build has no SpectraGate"
    exit 0
fi

if [ -n "${TARGET_BUILD_DIR:-}" ]; then
    DEST="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/$NAME.onnx"
    if ! cmp -s "$SRC" "$DEST" 2>/dev/null; then cp "$SRC" "$DEST"; fi
else
    echo "$SRC"
fi
