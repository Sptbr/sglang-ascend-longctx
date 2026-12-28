#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
src=${SGLANG_ROOT:-/sgl-workspace/sglang}
test "$(git -C "$src" rev-parse HEAD)" = 168f85b3a1d85935da845cef2dd7fdd777329db1
git -C "$src" diff --quiet HEAD -- python/sglang
case "${PD_PROFILE:?set PD_PROFILE to fv, fr2, stage or direct}" in
  fv|fr2) launcher="launch_${PD_PROFILE}.sh" ;;
  stage|direct) launcher=launch_fr2.sh ;;
  *) echo "Unsupported profile" >&2; exit 2 ;;
esac
case "${1:-}" in
  router) exec bash "$launcher" router ;;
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
if [[ "$1" = prefill && ( "$PD_PROFILE" = stage || "$PD_PROFILE" = direct ) ]]; then
  git apply --check ../pipeline.patch
  git apply ../pipeline.patch
  if [[ "$PD_PROFILE" = direct ]]; then
    git apply --check ../direct.patch
    git apply ../direct.patch
  fi
fi
if [[ "${PD_P_DP:-1}" != 1 ]]; then
  [[ "$PD_PROFILE" = direct && "${PD_P_DP}" =~ ^(2|4)$ ]] || exit 2
  git apply --check ../lanes.patch
  git apply ../lanes.patch
  if [[ "$1" = prefill ]]; then
    git apply --check ../lanes_cache.patch
    git apply ../lanes_cache.patch
  fi
fi
if [ "$1" = decode ]; then
 if [[ "${PD_D_WIDE:-0}" = 1 ]]; then
   [[ "$PD_PROFILE" = direct ]] || exit 2
   git apply --check ../wide.patch
   git apply ../wide.patch
 fi
 git apply --check ../rope.patch
 git apply ../rope.patch
 test "$(sha256sum python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py | cut -d' ' -f1)" = 25b0d35f2d2aff9a1f35cf64bcb7e717b0f1cee992bcf468cd66cbe6fb420dfc
fi
git -C "$src" rev-parse HEAD
sha256sum ../*.patch "../$launcher" python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py
PYTHONPATH="$PWD/python" python3 -c 'import importlib.util,os;p=importlib.util.find_spec("sglang").origin;print(p); assert p.startswith(os.getcwd()+"/python/")'
cd "$work"
exec bash "$launcher" "$@"
