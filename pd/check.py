"""Offline checks. Run with Python 3.10+ and a clean SGLang v1.0.0 source tree."""
import ast
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
RT = Path("python/sglang/srt")
INDEX = RT / "layers/attention/dsa/dsa_npu_indexer.py"
MLA = RT / "hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py"
FIXED = "25b0d35f2d2aff9a1f35cf64bcb7e717b0f1cee992bcf468cd66cbe6fb420dfc"


def apply(source, dest, patches):
    for patch in patches:
        for path in re.findall(r"^--- a/(.*)$", patch.read_text(), re.M):
            path = Path(path)
            assert path.is_relative_to(RT) and ".." not in path.parts
            if not (dest / path).exists():
                (dest / path).parent.mkdir(parents=True, exist_ok=True)
                (dest / path).write_bytes((source / path).read_bytes().replace(b"\r\n", b"\n"))
        git = ["git", "-c", "core.autocrlf=false", "apply"]
        subprocess.run([*git, "--check", patch], cwd=dest, check=True)
        subprocess.run([*git, patch], cwd=dest, check=True)
    for path in dest.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")


def functions(tree, *names):
    for file in (INDEX, MLA):
        module = ast.parse((tree / file).read_bytes())
        for node in module.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                yield node


def test_guards(tree):
    ctx = dict(_PD_P_PIPELINE=True, dsa_use_prefill_cp=lambda b: True,
               get_token_to_kv_pool=lambda: NS(index_k_scale_buffer=None))
    nodes = list(functions(tree, "_pd_count", "_pd_can_stage"))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "guards", "exec"), ctx)
    can = ctx["_pd_can_stage"]
    layer = NS(skip_topk=False, is_nextn=False, rotary_emb=True,
               indexer=NS(rotary_emb=NS(is_neox_style=True)), layer_id=1)
    batch = NS(attn_cp_metadata=NS(_pair_width=1024), dsa_cp_metadata_prepared=True)
    assert can(layer, batch, False) and not can(layer, batch, True)
    for obj, attr, value in (
        (layer, "skip_topk", True), (layer, "is_nextn", True),
        (layer, "layer_id", 0), (layer, "layer_id", 61),
        (batch, "attn_cp_metadata", None), (batch, "dsa_cp_metadata_prepared", False),
        (layer.indexer.rotary_emb, "is_neox_style", False),
    ):
        old = getattr(obj, attr)
        setattr(obj, attr, value)
        assert not can(layer, batch, False)
        setattr(obj, attr, old)
    for k in (1024, 1536, 2048):
        ctx["_PD_MIDDLE_K"] = k
        for i in range(61):
            assert ctx["_pd_count"](i, 2048) == (k if i in range(8, 52) else 2048)
            assert ctx["_pd_count"](i, 512) == 512


def main(source):
    for profile in ("fv", "fr2", "stage", "direct"):
        for role in ("prefill", "decode"):
            patches = [HERE / (role + ".patch")] if profile != "fv" else []
            if role == "decode":
                patches.append(HERE / "rope.patch")
            elif profile in ("stage","direct"):
                patches.append(HERE / "pipeline.patch")
                if profile == "direct":
                    patches.append(HERE / "direct.patch")
            with tempfile.TemporaryDirectory() as temp:
                dst = Path(temp)
                apply(source, dst, patches)
                if role == "decode":
                    assert hashlib.sha256((dst / INDEX).read_bytes()).hexdigest() == FIXED
                elif profile in ("stage","direct"):
                    test_guards(dst)
                print(profile, role, "OK")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
