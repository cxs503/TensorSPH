"""Independent process RSS high-water probe for one SPH Jacobian action."""
import json
import resource
import subprocess
import sys
from pathlib import Path

import torch
from examples.adnum_c17 import case


def probe(n, mode):
    torch.set_num_threads(1)
    op, x, _ = case(6)
    for _ in range(3):
        op.action(x, x, backend=mode)
    op, x, _ = case(n)
    v = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(42))
    x = x+.0001*v
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = op.action(x, v, backend=mode)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(particles=n*n, mode=mode, baseline_kib=before, peak_kib=after,
                delta_kib=after-before, output_bytes=out.numel()*out.element_size())


if __name__ == '__main__':
    if len(sys.argv) == 3:
        print(json.dumps(probe(int(sys.argv[1]), sys.argv[2])))
    else:
        rows = []
        for n in (6, 12, 16):
            for mode in ('analytic', 'fd', 'ad'):
                row = json.loads(subprocess.check_output(
                    [sys.executable, '-m', 'examples.adnum_c17_memory', str(n), mode], text=True))
                rows.append(row)
                print(row, flush=True)
        Path('c17_memory.json').write_text(json.dumps(rows, indent=2)+'\n')
