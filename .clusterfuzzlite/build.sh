#!/bin/bash -eu
compile_python_fuzzer "$SRC/jarvis/fuzz/fuzz_viseme.py" \
  --add-data "$SRC/jarvis/core:core" \
  --hidden-import=core.viseme
