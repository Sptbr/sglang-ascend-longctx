"""Offline CPU check of the actual direct scatter helper and its fallback guards."""
import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS

import torch

from check import HERE, apply, functions
from check_keys import run as check_keys


def test_direct(source, cp=32):
    torch.manual_seed(239)
    torch.set_num_threads(2)
    pool=NS(dtype=torch.bfloat16, dsa_kv_cache_store_fp8=False)
    parallel=NS(dcp_enabled=False,attn_cp_size=cp)
    ctx=dict(torch=torch, _is_npu_arch35=False, get_token_to_kv_pool=lambda:pool,
             runtime_context=NS(get_parallel=lambda:parallel),get_dsa_token_shard_plan=lambda _:None)
    impl=list(functions(source, "_pd_packed_slots", "_pd_can_direct"))
    exec(compile(ast.Module(body=impl,type_ignores=[]),"direct","exec"),ctx)
    gate=ctx["_pd_can_direct"]
    m=NS(kv_lora_rank=512,qk_rope_head_dim=64,
         indexer=NS(index_topk=2048,num_init_tokens=0,num_local_tokens=0))
    meta=NS(bs=1,_pair_width=128)
    b=NS(attn_cp_metadata=meta,out_cache_loc=torch.arange(256*cp))
    assert gate(m,b,256) and not gate(m,b,255)
    for obj,attr,value in (
        (parallel,"attn_cp_size",4),(parallel,"dcp_enabled",True),
        (pool,"dtype",torch.int8),(pool,"dsa_kv_cache_store_fp8",True),
        (meta,"bs",2),(meta,"_pair_width",64),(m,"kv_lora_rank",256),
        (m.indexer,"num_init_tokens",8),(m.indexer,"num_local_tokens",4),
        (m.indexer,"index_topk",1024),(b,"out_cache_loc",torch.arange(8191)),
    ):
        old=getattr(obj,attr)
        setattr(obj,attr,value)
        assert not gate(m,b,256)
        setattr(obj,attr,old)
    for n in (8192,8256,16384,32768,49152,65536):
        width=n//(2*cp)
        locations=torch.randperm((n+127)//128+3)[:,None]*128+torch.arange(128)
        loc=locations.flatten()[:n]
        perm=torch.tensor([j for rank in range(cp) for j in (rank,2*cp-1-rank)])
        logical=torch.arange(n).reshape(2*cp,width)[perm].reshape(-1)
        slots=ctx["_pd_packed_slots"](loc,width,cp)
        assert torch.equal(slots,loc[logical])
        for dim in (128,576):
            data=torch.randint(0,250,(n,dim),dtype=torch.uint8).bfloat16()
            packed=data[logical]
            old=torch.zeros(locations.numel(),dim,dtype=torch.bfloat16)
            new=torch.zeros_like(old)
            old[loc]=data
            if dim==128:
                new[slots]=packed
            else:
                new[slots,:512]=packed[:,:512].contiguous()
                new[slots,512:]=packed[:,512:].contiguous()
            assert torch.equal(old,new)
    print(f"CP{cp}: 12 cache comparisons and 12 negative guards passed")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp)
        apply(Path(sys.argv[1]),dst,[HERE/n for n in ("prefill.patch","pipeline.patch","direct.patch")])
        test_direct(dst)
        check_keys(dst)
        apply(Path(sys.argv[1]),dst,[HERE/"lanes.patch",HERE/"lanes_cache.patch"])
        for cp in (16,8):
            test_direct(dst,cp)
