

# --------------------------------------------------------------------------- #
# 3-D lattice
# --------------------------------------------------------------------------- #
def lattice_positions_3d(box: float, dx: float):
    """3-D lattice positions in a periodic box."""
    n = int(round(box / dx))
    if abs(n * dx - box) > 1e-12 * box:
        raise ValueError(f"dx={dx:g} does not close the periodic box L={box:g}")
    line = (torch.arange(n, dtype=torch.float64) + 0.5) * dx
    gx, gy, gz = torch.meshgrid(line, line, line, indexing="ij")
    return torch.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), dim=-1)


# --------------------------------------------------------------------------- #
# Vortex-ring initial condition (Biot-Savart, thin core, core-cutoff)
# --------------------------------------------------------------------------- #
def vortex_ring_velocity_3d(pos, box, R, r0, Gamma, N_seg=4000):
    """Initial velocity field of a Lamb-Oseen vortex ring (thin-core Biot-Savart).

    The ring is a circle of radius R in the x-y plane, centred at the box centre.
    The velocity at each particle is the Biot-Savart integral over the ring:

        u(P) = (Gamma/4pi) * int (dl x (P - s)) / |P - s|^3

    with a core cutoff (segments within r0 of P are excluded) to regularise the
    self-term.  The ring axis is the z-axis through the box centre, so the
    self-induced (propagation) velocity is the axial (z) component.
    """
    device = pos.device
    dtype = pos.dtype
    centre = 0.5 * box
    theta = torch.linspace(0.0, 2.0 * math.pi, N_seg, endpoint=False,
                           device=device, dtype=dtype)
    dtheta = 2.0 * math.pi / N_seg
    # Ring centre-line positions s(theta) and tangent line elements dl.
    s = torch.stack((
        R * torch.cos(theta),
        R * torch.sin(theta),
        torch.zeros_like(theta),
    ), dim=-1)
    s = s + torch.tensor([centre, centre, centre], dtype=dtype, device=device)
    dl = torch.stack((
        -R * torch.sin(theta),
        R * torch.cos(theta),
        torch.zeros_like(theta),
    ), dim=-1) * dtheta

    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    chunk = 128
    pref = Gamma / (4.0 * math.pi)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        P = pos[i0:i1]                                   # (c, 3)
        diff = P.unsqueeze(1) - s.unsqueeze(0)           # (c, N_seg, 3)
        r2 = (diff * diff).sum(dim=-1)                    # (c, N_seg)
        r = torch.sqrt(r2)
        mask = (r > r0).to(dtype)                         # core cutoff
        cross = torch.cross(dl.unsqueeze(0), diff)        # (c, N_seg, 3)
        denom = (r2 * r).clamp_min(1e-30)
        integrand = cross / denom.unsqueeze(-1) * mask.unsqueeze(-1)
        vel[i0:i1] = pref * integrand.sum(dim=1)
    return vel


def ring_radial_distance(pos, box, R, z_centre):
    """Radial distance of each particle from the ring centre-line.

    The ring is the circle of radius R in the plane z = z_centre, centred at
    (box/2, box/2).  For a particle at (x, y, z):
        r_xy = sqrt((x-cx)^2 + (y-cy)^2)   (cylindrical radius about the axis)
        d = sqrt((r_xy - R)^2 + (z - z_centre)^2)   (distance to the ring)
    """
    cx = cy = 0.5 * box
    d = minimum_image_3d(pos - torch.tensor([cx, cy, z_centre],
                                            dtype=pos.dtype, device=pos.device), box)
    r_xy = torch.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
    return torch.sqrt((r_xy - R) ** 2 + d[:, 2] ** 2)


# --------------------------------------------------------------------------- #
# Reference solution (re-derived inside the driver)
# --------------------------------------------------------------------------- #
def reference_verification(R, r0, Gamma, nu, t_end):
    """Re-derive both reference values (closed form + numerical cross-check)."""
    # (1) Ring self-induced velocity, thin-core classical (Lamb 1932 Sec. 103).
    U_closed = Gamma / (4.0 * math.pi * R) * (math.log(8.0 * R / r0) - 0.25)
    # Numerical Biot-Savart cross-check (core cutoff at r0).
    N_seg = 200000
    theta = torch.linspace(0.0, 2.0 * math.pi, N_seg, endpoint=False, dtype=torch.float64)
    dtheta = 2.0 * math.pi / N_seg
    # Axial (z) self-induced velocity at a point P on the ring.
    # By symmetry u_z = (Gamma/4pi) * int (1-cos th) / (2 R^2 sin^3(th/2)) R dth
    # with the self-term (|th| < th_cut, r < r0) excluded.
    th = theta
    r = 2.0 * R * torch.sin(th / 2.0)          # chord distance from P
    mask = (r > r0).to(torch.float64)
    integrand = (1.0 - torch.cos(th)) / (2.0 * R * R * torch.sin(th / 2.0) ** 3)
    U_num = float(Gamma / (4.0 * math.pi) * (integrand * mask).sum() * R * dtheta)
    # (2) Core radius evolution (Oseen 1911).
    r_core_t = r0 * math.sqrt(1.0 + 4.0 * nu * t_end / r0 ** 2)
    return {
        "U_ring_closed_form": U_closed,
        "U_ring_biot_savart_numeric": U_num,
        "U_ring_ref": U_closed,
        "r_core_t_closed_form": r_core_t,
        "r_core_t_ref": r_core_t,
        "t_end": t_end,
    }


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def measure_ring(pos, vel, box, R, t):
    """Ring propagation speed (z-centroid) and core radius at one instant."""
    # Velocity magnitude.
    umag2 = (vel * vel).sum(dim=-1)
    umag = torch.sqrt(umag2)
    # z-centroid of the velocity-squared-weighted cloud = ring centre z.
    w = umag2
    z_centre = float((w * pos[:, 2]).sum() / w.sum().clamp_min(1e-30))
    # Radial distance from the ring centre-line.
    d = ring_radial_distance(pos, box, R, z_centre)
    # Velocity magnitude binned by radial distance d; core radius = d at peak.
    dmax = float(d.max())
    nb = 60
    edges = torch.linspace(0.0, dmax, nb + 1, dtype=pos.dtype, device=pos.device)
    bin_idx = torch.bucketize(d, edges) - 1
    bin_idx = bin_idx.clamp(0, nb - 1)
    bin_sum = torch.zeros(nb, dtype=pos.dtype, device=pos.device).index_add(0, bin_idx, umag)
    bin_cnt = torch.zeros(nb, dtype=pos.dtype, device=pos.device).index_add(0, bin_idx, torch.ones_like(umag))
    bin_avg = bin_sum / bin_cnt.clamp_min(1.0)
    # Peak of the binned profile (ignore the first bin, which is the core centre).
    peak_bin = int(torch.argmax(bin_avg[1:])) + 1
    d_centre = float(0.5 * (edges[peak_bin] + edges[peak_bin + 1]))
    # Axial (z) velocity of the ring core (mean over the core band).
    core_band = (d < 2.0 * d_centre) & (d > 0.0)
    uz_core = float(vel[:, 2][core_band].mean()) if core_band.any() else 0.0
    return {
        "t": t,
        "z_centre": z_centre,
        "r_core_measured": d_centre,
        "uz_core": uz_core,
        "u_max": float(umag.max()),
        "dmax": dmax,
        "profile_d": [float(x) for x in 0.5 * (edges[:-1] + edges[1:])],
        "profile_umag": [float(x) for x in bin_avg],
    }


# --------------------------------------------------------------------------- #
# Solver arm: incompressible periodic SPH (3-D) on the vortex ring
# --------------------------------------------------------------------------- #
def run_arm(dx, *, R, r0, Gamma, nu, box, rho0, t_end, sample_times,
            courant=0.05, h_factor=1.2, shifting=0.3):
    """ISPH arm on the 3-D Lamb-Oseen vortex ring."""
    pos = lattice_positions_3d(box, dx)
    vol = torch.full((pos.shape[0],), (box ** 3) / pos.shape[0], dtype=torch.float64)
    vel = vortex_ring_velocity_3d(pos, box, R, r0, Gamma)
    h = h_factor * dx
    u0max = float(torch.linalg.vector_norm(vel, dim=-1).max())
    dt = min(courant * h / u0max, h * h / (16.0 * nu))
    steps = max(2, int(round(t_end / dt)))
    if steps % 2:
        steps += 1
    dt = t_end / steps
    samples = {}
    history = []
    t = 0.0
    t_wall = time.time()
    sample_steps = {}
    for st in sample_times:
        k = int(round(st / dt))
        sample_steps[k] = st
    for step in range(steps + 1):
        if step % 20 == 0 or step in sample_steps or step == steps:
            m = measure_ring(pos, vel, box, R, t)
            history.append({"t": t, "z_centre": m["z_centre"],
                            "r_core": m["r_core_measured"], "u_max": m["u_max"]})
            if step in sample_steps:
                samples[sample_steps[step]] = m
        if step == steps:
            break
        pairs = periodic_pairs_3d(pos, 2.0 * h, box)
        # Predictor: viscous step
        u_star = vel + dt * viscous_laplacian_3d(pos, vel, vol, pairs, h, box, nu)
        # Corrector: projection
        vel, _ = project_3d(pos, u_star, vol, pairs, h, box, rho0, dt)
        # Particle shifting (regularisation)
        if shifting > 0:
            pos = shift_positions_3d(pos, vol, pairs, h, box,
                                     amplitude=shifting, dx=dx, speed=vel, dt=dt)
        t += dt
    return {
        "arm": "A_isph_projection_3d",
        "dx": dx, "h": h, "h_factor": h_factor, "particles": int(pos.shape[0]),
        "steps": steps, "dt": dt, "courant": courant, "shifting": shifting,
        "t_end": t_end, "wall_seconds": time.time() - t_wall,
        "samples": {f"{k:.4f}": v for k, v in samples.items()},
        "history": history,
    }
