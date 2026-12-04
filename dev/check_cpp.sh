#!/bin/bash
# dev/check_cpp.sh [pull|push]: cpp/ is sokrypton/colabfold-cpp, a git subtree here and in the other port
# (colabfold-cuda / colabfold-metal). With no argument it FAILS when this checkout's committed cpp/ is not
# colabfold-cpp's main tree - the check that replaced mirroring cpp/ by hand between the two ports.
#   pull  bring colabfold-cpp's main into cpp/ (git subtree pull --squash)
#   push  send this port's cpp/ commits to colabfold-cpp's main (git subtree push), then pull in the other port
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://github.com/sokrypton/colabfold-cpp.git
case "${1:-check}" in
  pull) exec git subtree pull --prefix=cpp "$URL" main --squash -m "cpp/: colabfold-cpp's main (subtree pull)" ;;
  push) exec git subtree push --prefix=cpp "$URL" main ;;
  check) ;;
  *) echo "usage: dev/check_cpp.sh [pull|push]" >&2; exit 2 ;;
esac
git fetch -q "$URL" main
want=$(git rev-parse 'FETCH_HEAD^{tree}'); have=$(git rev-parse HEAD:cpp)
if [ "$want" = "$have" ]; then
  echo "cpp/ is colabfold-cpp's main ($(git rev-parse --short FETCH_HEAD))"
else
  echo "cpp/ differs from colabfold-cpp's main ($(git rev-parse --short FETCH_HEAD)):" >&2
  git diff --stat FETCH_HEAD HEAD:cpp >&2 || true
  echo "  edited here?  dev/check_cpp.sh push, then dev/check_cpp.sh pull in the other port" >&2
  echo "  behind?       dev/check_cpp.sh pull" >&2
  exit 1
fi
if ! git diff --quiet -- cpp || ! git diff --cached --quiet -- cpp; then
  echo "(and cpp/ has uncommitted changes - they reach colabfold-cpp only once committed and pushed)" >&2
fi
