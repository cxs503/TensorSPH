"""Independent Linux high-water RSS probe of one coupled force action."""
import json
import resource
import subprocess
import sys
from pathlib import Path

import torch
from examples.adnum_c16 import case


def probe(n, mode):
    torch.set_num_threads(1)
    op, q, _ = case(6)
    for _ in range(3):
        op.action(q, q, backend=mode)
    op, q, _ = case(n)
    d = torch.randn(q.shape, dtype=q.dtype, generator=torch.Generator().manual_seed(42))
    q = q+.0001*d
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = op.action(q, d, backend=mode)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(cloud=n*n, fluid=op.nf, rod=len(q)-op.nf, mode=mode, baseline_kib=before,
                peak_kib=after, delta_kib=after-before, output_bytes=out.numel()*out.element_size())


if __name__ == '__main__':
    if len(sys.argv) == 3:
        print(json.dumps(probe(int(sys.argv[1]), sys.argv[2])))
    else:
        rows = []
        for n in (6, 12, 16):
            for mode in ('analytic', 'fd', 'ad'):
                row = json.loads(subprocess.check_output(
                    [sys.executable, '-m', 'examples.adnum_c16_memory', str(n), mode], text=True))
                rows.append(row)
                print(row, flush=True)
        Path('c16_memory.json').write_text(json.dumps(rows, indent=2)+'\n')
