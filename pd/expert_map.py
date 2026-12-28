"""One expert per router group on each P rank. No replication or calibration."""
import hashlib
import json
import sys
from pathlib import Path


def make_map(config):
    expected = dict(num_hidden_layers=61, n_routed_experts=256, n_group=8,
                    num_experts_per_tok=8, topk_group=4)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Only DeepSeek-V3.2 with 8 routing groups and EP32 is supported")
    # The input to SGLang is physical slot -> logical expert. Each logical
    # group has its own shift and odd stride (invertible modulo 32).
    rows = []
    for layer in range(61):
        row = []
        for rank in range(32):
            for group in range(8):
                local = ((2*group+1)*rank + 11*group + (2*group+3)*layer) % 32
                row.append(group*32+local)
        assert sorted(row) == list(range(256))
        assert all([i//32 for i in row[r:r+8]] == list(range(8)) for r in range(0, 256, 8))
        rows.append(row)
    return {"physical_to_logical_map": rows}


if __name__ == "__main__":
    blob = json.dumps(make_map(json.loads(Path(sys.argv[1]).read_bytes())),
                      separators=(",", ":")).encode()
    Path(sys.argv[2]).write_bytes(blob)
    print("PD_EP_SPREAD", hashlib.sha256(blob).hexdigest(), flush=True)
