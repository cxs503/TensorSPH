"""Compare the rotating-face velocity and traction maps with autodiff and rigid motion."""

import json
import math
import statistics
import time

import torch

from tensorsph.fsi2_turek_hron import (
    FSI2Case,
    _beam_structural_load,
    beam_boundary_geometry,
    beam_face_velocity,
)


def measure(n, repetitions=15):
    case = FSI2Case(dx=0.02, rotating_beam_faces=True)
    x = torch.linspace(0.0, case.beam_length, n, dtype=torch.float64)
    nodes = torch.stack((x, 0.035 * torch.sin(2 * math.pi * x / case.beam_length)), dim=1)
    pos, _, interp, _ = beam_boundary_geometry(nodes, case)
    generator = torch.Generator().manual_seed(n)
    velocity = torch.randn(nodes.shape, generator=generator, dtype=nodes.dtype)
    force = torch.randn(pos.shape, generator=generator, dtype=nodes.dtype)
    omega = 2.0
    rigid = omega * torch.stack((-nodes[:, 1], nodes[:, 0]), dim=1)
    rigid_face = omega * torch.stack((-pos[:, 1], pos[:, 0]), dim=1)

    def geometry(q):
        return beam_boundary_geometry(q, case)[0]

    def autodiff():
        _, speed = torch.func.jvp(geometry, (nodes,), (velocity,))
        _, adjoint = torch.func.vjp(geometry, nodes)
        return speed, adjoint(force)[0] * case.load_scale

    def direct():
        return beam_face_velocity(case, nodes, velocity, interp), _beam_structural_load(
            case, None, nodes, interp, force
        )

    exact_speed, exact_load = autodiff()
    speed, load = direct()
    cpu = {"direct": [], "autodiff": []}
    for i in range(repetitions):
        operations = (("direct", direct), ("autodiff", autodiff))
        for name, operation in operations if i % 2 == 0 else reversed(operations):
            start = time.process_time()
            operation()
            cpu[name].append(time.process_time() - start)
    return dict(
        nodes=n,
        face_sites=len(pos),
        repetitions=repetitions,
        max_velocity_difference_m_s=float((speed - exact_speed).abs().max()),
        max_nodal_load_difference_N_m=float((load - exact_load).abs().max()),
        rigid_rotation_velocity_error_m_s=float(
            (beam_face_velocity(case, nodes, rigid, interp) - rigid_face).abs().max()
        ),
        virtual_power_difference_W_m=abs(
            float((force * speed).sum() * case.load_scale - (load * velocity).sum())
        ),
        median_process_seconds={name: statistics.median(v) for name, v in cpu.items()},
    )


if __name__ == "__main__":
    print(json.dumps([measure(n) for n in (2, 18, 36)], indent=2, allow_nan=False))
