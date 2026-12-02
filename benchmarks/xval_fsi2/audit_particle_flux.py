"""Audit startup-to-checkpoint inlet delivery against the analytic parabolic flux."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import build_case
from tensorsph.fsi2_turek_hron import initial_state


def ramp_integral(t, duration):
    """Integral of the published half-cosine rise followed by constant speed."""
    if duration <= 0:
        return t
    until = min(t, duration)
    return .5 * (until - duration / math.pi * math.sin(math.pi * until / duration)) + t - until


def audit(blob, through):
    meta = blob["meta"]
    dx, ramp = meta["dx"], meta.get("ramp_time", 1.)
    case = build_case(dx, meta["u_mean"], meta["c0"], meta["ratio"], meta.get("ae", 5600.), ramp)
    history = blob["history"]
    times = np.asarray(history["t"], dtype=float)
    counts = np.asarray(history["n_fluid"])
    dt = case.dt()
    if (not len(times) or times.shape != counts.shape or not (0 < through <= times[-1]) or
            not np.allclose(times, dt * np.arange(1, len(times)+1), atol=1.e-9, rtol=0.)):
        raise ValueError("expected an uninterrupted fixed-step history from startup")
    if np.min(counts) <= 0 or dx/2 >= case.cylinder_x - case.cylinder_d/2 - dx/2:
        raise ValueError("audit requires a populated channel with a clear injection column")
    ends = int(np.searchsorted(times, through, side="right"))
    if not ends:
        raise ValueError("window precedes the first sample")
    left = np.r_[0., times[:-1]]
    weights = .5 * (1 - np.cos(np.pi * np.minimum(left / ramp, 1))) if ramp > 0 else np.ones_like(left)
    # Recover accepted integer row emissions and check fractional remainders
    # against the independently saved row-clock state at the checkpoint end.
    rows = np.arange(.5 * dx, case.channel_height, dx)
    profile = 4 * case.inlet_u_max * rows * (case.channel_height-rows) / case.channel_height**2
    final_distance = profile * dt * weights.sum()
    saved = blob["tensors"]["inflow_deficit_rows"].numpy()
    if saved.shape != rows.shape:
        raise ValueError("row count differs from checkpoint")
    emitted = np.rint((final_distance-saved)/dx)
    error = np.max(np.abs(final_distance - dx*emitted - saved))
    if (not np.isfinite(error) or error > 1.e-9 * dx or np.any(emitted < 0) or
            np.any(saved < 0) or np.any(saved >= dx)):
        raise ValueError("reconstructed inlet clock differs from saved remainders")
    distance = profile * dt * weights[:ends].sum()
    if ends == len(times):
        injections = int(emitted.sum())
    else:
        scaled = distance / dx
        if np.any((scaled > 0) & (abs(scaled - np.rint(scaled)) < 1.e-10)):
            raise ValueError("prefix falls on an ambiguous discrete injection threshold")
        injections = int(np.floor(scaled).sum())
    t = float(times[ends-1])
    n0 = len(initial_state(case).fluid_pos)
    n1 = int(counts[ends-1])
    delivered = case.inlet_u_mean() * case.channel_height * ramp_integral(t, ramp)
    return dict(settings=meta, steps=ends, end_s=t, initial_particles=n0, final_particles=n1,
                reconstructed_injections=injections, inferred_removals=n0+injections-n1,
                reference_inlet_area_m2=delivered, row_quadrature_area_m2=float(distance.sum()*dx),
                emitted_lattice_area_m2=injections*dx**2, unspent_row_area_m2=float(distance.sum()*dx-injections*dx**2),
                clock_verification_end_s=float(times[-1]), maximum_checkpoint_clock_error_m=float(error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="+", type=Path)
    parser.add_argument("--through", required=True, type=float)
    args = parser.parse_args()
    print(json.dumps([audit(torch.load(p, weights_only=True, map_location="cpu"), args.through)
                      for p in args.checkpoint], indent=2, allow_nan=False))
