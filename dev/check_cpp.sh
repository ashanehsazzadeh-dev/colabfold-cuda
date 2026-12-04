#!/bin/bash
# dev/check_cpp.sh [pull|push]: cpp/ is sokrypton/colabfold-cpp, a git SUBMODULE here and in the other port
# (colabfold-cuda / colabfold-metal). With no argument it FAILS unless cpp/ is checked out at the commit this port pins,
# with nothing uncommitted, and that commit is colabfold-cpp's main - so both ports build the same featuriser.
#   pull  move cpp/ to colabfold-cpp's main and stage the new pin (then commit it)
#   push  push cpp/'s current commit to colabfold-cpp's main, then stage the pin here (and pull in the other port)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -e cpp/.git ] || { echo "cpp/ is not checked out: git submodule update --init" >&2; exit 1; }
case "${1:-check}" in
  pull) git -C cpp fetch -q origin main && git -C cpp checkout -q --detach FETCH_HEAD && git add cpp
        echo "cpp/ now at colabfold-cpp's main ($(git -C cpp rev-parse --short HEAD)); commit the pin"; exit 0 ;;
  push) git -C cpp push origin HEAD:main && git add cpp
        echo "pushed cpp/ $(git -C cpp rev-parse --short HEAD) to colabfold-cpp's main; commit the pin, then pull in the other port"; exit 0 ;;
  check) ;;
  *) echo "usage: dev/check_cpp.sh [pull|push]" >&2; exit 2 ;;
esac
pin=$(git rev-parse HEAD:cpp); have=$(git -C cpp rev-parse HEAD)
git -C cpp fetch -q origin main; main=$(git -C cpp rev-parse FETCH_HEAD)
bad=0
[ "$have" = "$pin" ] || { echo "cpp/ is checked out at $(git -C cpp rev-parse --short HEAD), the port pins ${pin:0:7} (git submodule update, or commit the new pin)" >&2; bad=1; }
[ -z "$(git -C cpp status --porcelain --untracked-files=no)" ] || { echo "cpp/ has uncommitted changes (commit them in cpp/, then dev/check_cpp.sh push)" >&2; bad=1; }
[ "$pin" = "$main" ] || { echo "the pin ${pin:0:7} is not colabfold-cpp's main ${main:0:7} (behind: dev/check_cpp.sh pull; ahead: dev/check_cpp.sh push)" >&2; bad=1; }
[ $bad = 0 ] && echo "cpp/ pins colabfold-cpp's main (${main:0:7})"
exit $bad
