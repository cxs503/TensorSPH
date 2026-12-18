#!/usr/bin/env python3
"""Splice the fixed operators into benchmarks/SPH-VORTEX-RING-3D/run.py."""
import re
from pathlib import Path

path = Path("/root/tp-agent/work/m33189/benchmarks/SPH-VORTEX-RING-3D/run.py")
src = path.read_text()

# --- 1. Replace periodic_pairs_3d (brute-force minimum-image, like 2D) ---
new_pairs = '''def periodic_pairs_3d(pos: torch.Tensor, cutoff: float, box: float, chunk: int = 1024):
    """Unordered i<j pairs under the minimum-image convention (3-D).

    Brute-force O(N^2) with the minimum-image convention, chunked to bound
    memory.  This is the *periodic* pair search: the previous implementation
    delegated to the non-periodic ``cell_linked_pairs`` and silently dropped
    every neighbour across the torus boundary (measured 16 vs 56 neighbours
    for a corner particle on a 10^3 lattice), which broke the operator
    consistency and destabilised the projection.
    """
    n = pos.shape[0]
    if n < 2:
        return torch.zeros(0, 2, dtype=torch.long, device=pos.device)
    index = torch.arange(n, device=pos.device)
    rows_i, rows_j = [], []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = pos[start:stop, None, :] - pos[None, :, :]
        block = block - box * torch.round(block / box)
        r2 = block.square().sum(dim=-1)
        ii = index[start:stop, None].expand(stop - start, n)
        jj = index[None, :].expand(stop - start, n)
        mask = (r2 < cutoff * cutoff) & (jj > ii)
        if not bool(mask.any()):
            continue
        rows_i.append(ii[mask])
        rows_j.append(jj[mask])
    if not rows_i:
        empty = torch.zeros(0, dtype=torch.long, device=pos.device)
        return torch.stack((empty, empty), dim=1)
    return torch.stack((torch.cat(rows_i), torch.cat(rows_j)), dim=1)'''

# --- 2. Replace divergence_3d (un-renormalized D, adjoint-consistent) ---
new_div = '''def divergence_3d(pos, u, vol, pairs, h, box, moments=None):
    """Divergence of velocity field (3-D), un-renormalized.

    ``D u|_i = sum_j V_j (u_j - u_i) . grad_i W_ij`` on the unordered pair
    list.  This is the *difference* divergence whose Euclidean adjoint is
    :func:`gradient_3d` (``G = -D^T``), so the ISPH projection is a true
    projection (``D u^{n+1} = 0`` to round-off).  The previous renormalized
    form (division by the first-moment ``b_i``) is first-order consistent on
    a disordered cloud but is *not* the adjoint of the gradient, which made
    the 3-D projection re-inject divergence every step (measured amplification
    factor 10.5 on a smooth field; see ``projection_adjoint`` module header).
    On the clean periodic lattice used here the un-renormalized form is
    first-order consistent to round-off (``div`` of the exact solenoidal
    Taylor-Green field is < 1e-14).
    """
    n = pos.shape[0]
    if pairs.numel() == 0:
        return torch.zeros(n, dtype=pos.dtype, device=pos.device)
    i, j, delta, gw = pair_geometry_3d(pos, pairs, h, box)
    du = ((u[j] - u[i]) * gw).sum(dim=1)
    out = torch.zeros(n, dtype=u.dtype, device=u.device)
    out = out.index_add(0, i, vol[j] * du)
    out = out.index_add(0, j, vol[i] * du)
    return out'''

# --- 3. Replace gradient_3d (adjoint gradient G = -D^T) ---
new_grad = '''def gradient_3d(pos, p, vol, pairs, h, box, moments=None):
    """Gradient of scalar field (3-D): the exact Euclidean adjoint of
    :func:`divergence_3d`, i.e. ``G p = -D^T p``.

    Derived from ``<D u, p> = sum_pairs (V_j p_i + V_i p_j) (u_j - u_i) . g_ij``
    by differentiating w.r.t. ``u``.  Sign convention: ``G p ~ grad p``.
    Pairing the correction with the *adjoint* of the measured divergence is
    what makes the ISPH step a projection (``D G = -D D^T``); the previous
    renormalized gradient was not the adjoint, so the leftover divergence was
    re-injected every step.
    """
    n = pos.shape[0]
    if pairs.numel() == 0:
        return torch.zeros((n, 3), dtype=pos.dtype, device=pos.device)
    i, j, delta, gw = pair_geometry_3d(pos, pairs, h, box)
    coef = vol[j] * p[i] + vol[i] * p[j]
    contrib = coef.unsqueeze(-1) * gw
    out = torch.zeros((n, 3), dtype=p.dtype, device=p.device)
    out = out.index_add(0, i, contrib)
    out = out.index_add(0, j, -contrib)
    return out'''

def replace_function(src, func_name, new_body):
    """Replace the body of a top-level function (up to the next top-level def)."""
    # Find the start of the function
    pattern = rf'^def {func_name}\('
    match = re.search(pattern, src, re.MULTILINE)
    if not match:
        raise ValueError(f"function {func_name} not found")
    start = match.start()
    # Find the next top-level def or end of file
    next_def = re.search(r'^def |^# ---|^class ', src[match.end():], re.MULTILINE)
    if next_def:
        end = match.end() + next_def.start()
    else:
        end = len(src)
    # Preserve the trailing separator comment if present
    old_block = src[start:end]
    # Find where the separator comment starts (if any)
    sep_match = re.search(r'\n# -{5,}', old_block)
    if sep_match:
        sep_and_after = old_block[sep_match.start():]
        old_block = old_block[:sep_match.start()]
    else:
        sep_and_after = ''
    return src[:start] + new_body + '\n\n' + src[start+len(old_block):]

src = replace_function(src, 'periodic_pairs_3d', new_pairs)
src = replace_function(src, 'divergence_3d', new_div)
src = replace_function(src, 'gradient_3d', new_grad)

path.write_text(src)
print(f"Updated {path}")
print(f"New size: {len(src)} bytes")
