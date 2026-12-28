"""CPU regression for the K-only branch, no Ascend libraries required."""
import ast
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from check import HERE, INDEX, apply


def run(src):
    tree = ast.parse((src / INDEX).read_bytes())
    function = next(x for x in ast.walk(tree)
                    if isinstance(x, ast.FunctionDef) and x.name == "forward_npu")
    # Run the real K-only code, with a CPU rotation and a stand-in CP gather.
    class Fallback(Exception):
        pass

    def fallback(_):
        raise Fallback

    def rotate(x, c, s):
        left, right = x.chunk(2, dim=-1)
        return x*c + torch.cat([-right, left], dim=-1)*s

    writes = []
    pool = NS(set_index_k_buffer=lambda *args: writes.append(args))
    cpu = NS(ops=NS(npu=NS(npu_rotary_mul=rotate)), cat=torch.cat,
             npu=NS(current_stream=lambda: None))
    backend = NS(forward_metadata=NS(seq_lens_cpu_int=[], seq_lens=[]))
    ctx = dict(get_attn_backend=lambda: backend, torch=cpu, _PD_REUSE=True,
               get_parallel=lambda: NS(dcp_enabled=False, attn_cp_rank=2),
               cp_gather_full_sequence_states=lambda k, b, s: k.flip(0),
               get_token_to_kv_pool=lambda: pool, _use_ag_after_qlora=False)
    module = ast.Module(body=[function], type_ignores=[])
    import __future__
    exec(compile(module, str(INDEX), "exec", flags=__future__.annotations.compiler_flag), ctx)
    f = ctx["forward_npu"]
    torch.manual_seed(174)
    mode = NS(is_extend=lambda: True, is_draft_extend_v2=lambda: False,
              is_target_verify=lambda: False)
    model = NS(dsa_enable_prefill_cp=True, index_topk=2048, num_init_tokens=0,
               num_local_tokens=0, rotary_emb=NS(is_neox_style=True), alt_stream=None,
               hidden_size=128, head_dim=128, rope_head_dim=64,
               wk=lambda x: (x*2,), k_norm=lambda x: x+1, wq_b=fallback)
    for rows in [256, 512, 1536, 2048]:
        pos = torch.arange(rows)
        sin, cos = [torch.randn(rows, 1, 1, 64) for _ in range(2)]
        x = torch.randn(rows, 128)
        q = torch.randn(rows, 4)
        candidates = torch.zeros(rows, 2048, dtype=torch.int32)
        meta = NS(_pd_stage_layer=9)
        b = NS(forward_mode=mode, attn_cp_metadata=meta,
               npu_indexer_sin_cos_cache=(sin, cos), out_cache_loc=pos)
        meta._pd_even_indices = (8, pos, candidates)
        result = f(model, x, q, pos, b, 9)
        assert result is candidates and meta._pd_even_indices is None
        layer, loc, full = writes.pop()
        assert layer == 9 and loc is pos
        key = model.k_norm(model.wk(x)[0])
        a, z = key.split([64, 64], dim=-1)
        a = rotate(a.view(rows, 1, 1, 64), cos, sin).view(rows, 1, 64)
        expected = torch.cat([a, z.unsqueeze(1)], dim=-1).view(rows, 128).flip(0)
        torch.testing.assert_close(full, expected, rtol=0, atol=0)
        for entry in [None, (6, pos, candidates), (8, pos.clone(), candidates),
                      (8, pos, candidates[1:])]:
            meta._pd_even_indices = entry
            try:
                f(model, x, q, pos, b, 9)
            except Fallback:
                assert not writes
            else:
                raise AssertionError("Expected ordinary Q projection")
    print("4 key-write checks and 16 fallback checks passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        apply(Path(sys.argv[1]), Path(tmp), [HERE/"prefill.patch", HERE/"pipeline.patch"])
        run(Path(tmp))
