#!/bin/bash
set -euo pipefail
h="$1"; name="$2"; out="$3"
here="$(dirname "$(realpath "$0")")"
if [ -f "$here/$name" ]; then
  cp "$here/$name" "$out"
  echo "$h  $out" | sha256sum -c -
  exit 0
fi
case "$name" in
  pytorch_model.bin|config.json|README.md)
    url="https://huggingface.co/state-spaces/mamba2-1.3b/resolve/c5b59d00ec85d313adea86a08cad2a43c962dd3b/$name" ;;
  tokenizer.json)
    url="https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/c292233c833e336628618a88a648727eb3dff0a7/tokenizer.json" ;;
  *)
    echo "unknown asset: $name" >&2; exit 1 ;;
esac
delay=5
for i in 1 2 3 4 5; do
  if curl -fL -C - --connect-timeout 30 --retry 10 --retry-delay 5 --retry-all-errors -sS -o "$out" "$url"; then
    if echo "$h  $out" | sha256sum -c -; then
      exit 0
    fi
    rm -f "$out"
  fi
  echo "retry $i/5 for $name in ${delay}s" >&2
  sleep "$delay"
  delay=$((delay * 2))
done
echo "failed to download $name after 5 attempts" >&2
exit 1
