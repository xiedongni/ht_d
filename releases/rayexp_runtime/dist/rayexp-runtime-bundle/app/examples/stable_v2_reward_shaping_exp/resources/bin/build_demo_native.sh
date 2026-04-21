#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <source.c> <output-library>" >&2
  exit 2
fi

SOURCE_PATH="$1"
OUTPUT_PATH="$2"
OUTPUT_DIR="$(dirname "$OUTPUT_PATH")"

mkdir -p "$OUTPUT_DIR"

case "$(uname -s)" in
  Linux)
    gcc -shared -fPIC "$SOURCE_PATH" -o "$OUTPUT_PATH"
    ;;
  Darwin)
    gcc -dynamiclib "$SOURCE_PATH" -o "$OUTPUT_PATH"
    ;;
  *)
    echo "unsupported build host: $(uname -s)" >&2
    exit 3
    ;;
esac

echo "$OUTPUT_PATH"
