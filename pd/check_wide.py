"""Test the patched proposal code on CPU, including mixed hits and misses."""
import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS

import torch
from check import HERE, RT, apply


def policy(dst):
    module = ast.parse((dst / RT / "speculative/pd_window.py").read_bytes())
    fn = next(n for n in module.body if getattr(n, "name", None) == "decide")
    ctx = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "policy", "exec"), ctx)
    choose = ctx["decide"]
    assert choose(3, 32, 8, 3) == 15
    assert choose(3, 32, 8, 0) == 3
    assert choose(15, 32, 8, 3) == 15
    assert choose(15, 31, 8, 8) == 3
    assert choose(15, 3, 3, 0) == 15


def proposals(dst):
    path = dst / RT / "speculative/pd_suffix.py"
    ctx = {"__name__": "suffix_check"}
    exec(compile(path.read_bytes(), path.name, "exec"), ctx)
    ctx["ENABLED"] = True
    refine = ctx["refine"]
    for width in (3, 15):
        for lag in (0, 1, width, width + 1):
            reqs = [NS(origin_input_ids=[], output_ids=[i, i+1]*20) for i in (1, 5, 8)]
            reqs[1].output_ids = list(range(40))
            batch = NS(reqs=reqs, sampling_info=NS(is_all_greedy=True),
                       forward_mode=NS(is_idle=lambda: False, is_decode=lambda: True),
                       seq_lens_cpu=torch.tensor([39+lag]*3))
            bonus = NS(bonus_tokens=torch.tensor([2-lag%2, 39, 0]))
            tokens = torch.full((3, width), 777)
            out = refine(batch, bonus, tokens, None, 1, width)
            expected = torch.tensor([1+(i+lag)%2 for i in range(width)])
            assert torch.equal(out[0], expected)
            assert torch.equal(out[1:], tokens[1:])
            assert (tokens == 777).all()
            for topk, probs in ((2, None), (1, torch.ones(1))):
                assert refine(batch, bonus, tokens, probs, topk, width) is tokens
            batch.sampling_info.is_all_greedy = False
            assert refine(batch, bonus, tokens, None, 1, width) is tokens


if __name__ == "__main__":
    for extra in ([], ["lanes"]):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)
            apply(Path(sys.argv[1]), dst, [HERE / (p+".patch")
                  for p in ["decode", *extra, "wide", "rope"]])
            proposals(dst)
            policy(dst)
    print("Wide-window patch stacks, mixed proposals, guards and thresholds OK")
