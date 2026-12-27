#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
src=${SGLANG_ROOT:-/sgl-workspace/sglang}
test "$(git -C "$src" rev-parse HEAD)" = 168f85b3a1d85935da845cef2dd7fdd777329db1
git -C "$src" diff --quiet HEAD -- python/sglang
case "${PD_PROFILE:?set PD_PROFILE to fv or fr2}" in
  fv|fr2) ;;
  *) echo "Unsupported profile" >&2; exit 2 ;;
esac
case "${1:-}" in
  router) exec bash "launch_${PD_PROFILE}.sh" router ;;
  prefill|decode) ;;
  *) echo "Expected prefill, decode, or router" >&2; exit 2 ;;
esac
mkdir copy
mkdir copy/python
cp -a "$src/python/sglang" copy/python/
cd copy
patch=../prefill.patch
if [ "$1" = decode ]; then patch=../decode.patch; fi
if [ "$PD_PROFILE" != fv ]; then git apply --check "$patch"; git apply "$patch";git apply -R --check "$patch";fi
if [ "$1" = decode ]; then
 git apply --check ../rope.patch
 git apply ../rope.patch
 test "$(sha256sum python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py | cut -d' ' -f1)" = 25b0d35f2d2aff9a1f35cf64bcb7e717b0f1cee992bcf468cd66cbe6fb420dfc
fi
git -C "$src" rev-parse HEAD
sha256sum ../*.patch "../launch_${PD_PROFILE}.sh" python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py
PYTHONPATH="$PWD/python" python3 -c 'import importlib.util,os;p=importlib.util.find_spec("sglang").origin;print(p); assert p.startswith(os.getcwd()+"/python/")'
cd "$work"
exec bash "launch_${PD_PROFILE}.sh" "$@"
