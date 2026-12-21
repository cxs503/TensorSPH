"""Variant of tensorsph.droplet_impact.rhs with a switchable wall body term.

Generated for the SPH-2D-ENERGY-CONSERVATION-DAM-BREAK hard-track diagnosis:
``wall_body_term=True`` reproduces the production ``rhs`` bit for bit;
``False`` drops the hydrostatic body-force term of the Adami eq. 11 wall
pressure extrapolation (everything else identical).
"""
from __future__ import annotations
import math
import torch
from tensorsph.droplet_impact import (  # noqa: F401
    VISCOUS_LAPLACIAN_FACTOR, cell_linked_pairs, compression_summation,
    rate_from_positions,
    average_inverse_reference_compression, cubic_spline_kernel,
    density_diffusion_rate, drop_wall_wall_pairs, free_surface_pressure,
    pair_kernels, tait_pressure, wall_mass,
    CompressionRegularization, COMPRESSION_RULES, COMPRESSION_NORMALIZATIONS,
)


def rhs_variant(pos, vel, mass, cfg: Config, pairs=None, wall=None, dt=None,
                 wall_body_term=True, wall_mode="adami", wall_normal_only=False,
                 wall_normals=None, wall_state=None, wall_smooth=1.0,
        wall_vel=None, wall_accel=None, state=None, split: bool = False,
                 wall_pressure_clamp: bool = True,
                 fluid_pressure_clamp: bool = True,
                 fluid_tension: float = 0.0,
        wrap_width: float | None = None, nu_field: torch.Tensor | None = None,
        density_offset: torch.Tensor | None = None, wall_plane_y=None):
    """Compute WCSPH RHS with pair-based compact-support interactions.

    ``density_offset`` is an optional material reference correction in kg/m³,
    added to the raw density sum before diffusion and the equation of state.

    ``state`` is an optional mutable dict carrying the cross-step scalar of the
    compression regularization (``AverageCompression``'s
    ``InverseReferenceCompression``).  Without it a
    ``density_regularization="compression"`` call is the *first* step of a run
    (the scalar still at its registered value 1); a driver that integrates over
    time must hand the same dict to every step.

    ``wall`` is an optional ``(W, D)`` tensor of static wall particles. When it
    is given, wall particles contribute to the fluid density summation, their
    pressure is extrapolated from neighbouring fluid pressure, and they exert
    pressure forces on the fluid. Viscosity acts between fluid particles and,
    when ``cfg.wall_friction > 0``, also between fluid particles and the static
    wall particles (whose velocity is zero), which imposes a no-slip tangential
    condition.

    ``dt`` is the step used by the diffusive density term. It defaults to
    ``cfg.dt``; an adaptive run passes the step it is actually taking, so the
    operator is not silently applied for a step that never happened.

    ``wall_vel`` and ``wall_accel`` describe a *moving* wall: a wavemaker paddle,
    whose particles translate rigidly with a prescribed motion
    (:mod:`tensorsph.wave_flume`). ``wall_vel`` enters the wall/fluid viscosity
    term (so ``wall_friction > 0`` means no-slip against the wall's own motion,
    not against rest) and ``wall_accel`` enters the wall-pressure extrapolation,
    where Adami et al. (2012, eq. 11) uses ``(g - a_w).(r_w - r_f)``. Both
    default to ``None``, which is the static-wall case and reproduces the
    previous numbers bit for bit.

    ``wall_plane_y`` optionally supplies horizontal boundary ordinates for
    tangential viscous extrapolation. Mark other sites with NaN. The fit
    uses wet-side particle samples and the prescribed physical wall speed.

    ``wrap_width`` makes the ``x`` direction periodic with that period: every
    pair separation is reduced to its minimum image,
    ``dx - L round(dx / L)``, before the kernel is evaluated. Nothing else
    changes -- the density summation, the wall extrapolation and the viscous
    terms all see the same wrapped separations, so the operator is exactly
    translation invariant in ``x`` instead of being truncated by a side wall.
    ``None`` (the default) is the previous code path, bit for bit; a caller
    that keeps a cached pair list must make sure every physical interaction
    within the support is in it, because the pair list is *not* rebuilt here
    (see :func:`tensorsph.lake_at_rest.periodic_pairs`).

    ``nu_field`` overrides the constant ``cfg.viscosity`` with a per-particle
    *kinematic* viscosity, shape ``(n,)``. It exists so a generalised-Newtonian
    closure (:mod:`tensorsph.rheology`) can drive this operator: the fluid/fluid
    pair value is the arithmetic mean of the two particles' viscosities, and a
    fluid/wall pair uses the fluid partner's value, which is the right rule for
    a mirror ghost because that ghost *is* the image of the same fluid particle.
    The wall blend factor (``cfg.wall_friction``) multiplies it as before, so the
    no-slip mechanism is untouched. ``None`` (the default) is the constant path,
    bit for bit; ``nu_field = full(n, cfg.viscosity)`` reproduces it as well,
    which ``tests/test_case_poiseuille_powerlaw.py`` pins.

    Returns ``(rho, pressure, acceleration)`` for the fluid particles.
    """
    h = cfg.h_factor * cfg.dx
    n = pos.shape[0]
    step_dt = cfg.dt if dt is None else float(dt)
    if pos.shape[1] != 2:
        raise ValueError(
            f"rhs implements 2-D smoothing only, got {pos.shape[1]} dimensions")
    if wall is None:
        all_pos, all_mass, nw = pos, mass, 0
    else:
        if wall.ndim != 2 or wall.shape[1] != pos.shape[1]:
            raise ValueError("wall must be (W, D) with the same D as pos")
        if wall.device != pos.device or wall.dtype != pos.dtype:
            raise ValueError("wall must share pos device and dtype")
        nw = wall.shape[0]
        all_pos = torch.cat((pos, wall), dim=0)
        all_mass = torch.cat((mass, wall_mass(cfg, nw, pos.device)), dim=0)

    if pairs is None:
        pairs = cell_linked_pairs(all_pos, 2.0 * h)
        # A freshly built list still contains wall-wall pairs; drop them before
        # paying for them. A cached list is filtered when it is built.
        pairs = drop_wall_wall_pairs(pairs, n)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
        raise ValueError("pairs must be a long tensor with shape (pair_count, 2)")
    if pairs.device != pos.device:
        raise ValueError("pairs and pos must be on the same device")
    if nu_field is not None:
        if not torch.is_tensor(nu_field) or nu_field.shape != (n,):
            raise ValueError(
                f"nu_field must be a tensor of shape ({n},), got "
                f"{None if not torch.is_tensor(nu_field) else tuple(nu_field.shape)}")
        if nu_field.device != pos.device or nu_field.dtype != pos.dtype:
            raise ValueError("nu_field must share pos device and dtype")
        if not bool(torch.isfinite(nu_field).all()):
            raise ValueError("nu_field must be finite")
        if bool((nu_field < 0).any()):
            raise ValueError("nu_field must be non-negative")

    zero = torch.zeros(n, dtype=pos.dtype, device=pos.device)
    rho_all = torch.zeros(n + nw, dtype=pos.dtype, device=pos.device)
    rho_all[:n] = mass * cubic_spline_kernel(zero, h)

    gravity = torch.zeros_like(pos)
    if pos.shape[1] > 1:
        gravity[:, 1] = -cfg.gravity

    if pairs.numel() == 0:
        rho = rho_all[:n].clamp_min(0.1 * cfg.rho0)
        result = (rho, tait_pressure(rho, cfg), gravity)
        if split:
            return (*result, {"reaction": pos.new_zeros((nw, pos.shape[1])),
                              "face_pressure": pos.new_zeros(nw)})
        return result

    i, j = pairs.unbind(dim=1)
    delta = all_pos[i] - all_pos[j]
    if wrap_width is not None:
        width = float(wrap_width)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError("wrap_width must be a positive finite length")
        delta = torch.stack(
            (delta[:, 0] - width * torch.round(delta[:, 0] / width),
             delta[:, 1]), dim=1)
    distance = torch.linalg.vector_norm(delta, dim=1)
    wij, grad_w = pair_kernels(delta, h)

    rho_all = rho_all.index_add(0, i, all_mass[j] * wij)
    rho_all = rho_all.index_add(0, j, all_mass[i] * wij)
    rho = rho_all[:n].clamp_min(0.1 * cfg.rho0)

    if density_offset is not None:
        if density_offset.shape != rho.shape or density_offset.device != rho.device:
            raise ValueError("density_offset must match the fluid particles")
        if density_offset.dtype != rho.dtype:
            raise ValueError("density_offset must have the fluid dtype")
        if cfg.density_regularization != "none" or cfg.density_renormalization:
            raise ValueError("density_offset requires unnormalised summation density")
        rho = (rho + density_offset).clamp_min(0.1 * cfg.rho0)

    if cfg.boundary_consistent_density and cfg.density_regularization != "none":
        # The compression regularizer *replaces* the summation density from a
        # reference volume, so an additive wall-mass correction would double
        # count the boundary support it already models.
        raise ValueError(
            "boundary_consistent_density corrects the summation density and "
            "cannot be combined with density_regularization != 'none'")

    if cfg.density_renormalization:
        # Shepard normalization of the summation density. Only the *truncation*
        # of the support is removed: on a complete lattice sum_j W_ij is S_full
        # and the factor is exactly 1, which is what the calibrated mass already
        # assumes.
        kernel_total = torch.zeros(n + nw, dtype=pos.dtype, device=pos.device)
        kernel_total = kernel_total.index_add(0, i, wij)
        kernel_total = kernel_total.index_add(0, j, wij)
        kernel_total[:n] = kernel_total[:n] + cubic_spline_kernel(zero, h)
        rho = (rho * (lattice_kernel_sum(h, cfg.dx)
                     / kernel_total[:n].clamp_min(1.0e-12))).clamp_min(0.1 * cfg.rho0)

    if cfg.density_diffusion > 0.0:
        # Fluid-fluid pairs only: the wall density is extrapolated from the
        # fluid, so diffusing into it would feed the extrapolation back into
        # the solved field.
        fluid_only = (i < n) & (j < n)
        radial = -(delta[fluid_only] * grad_w[fluid_only]).sum(dim=1)
        scale = (2.0 * cfg.density_diffusion * cfg.sound_speed
                 * cfg.h_factor * cfg.dx)
        rate = rate_from_positions(
            all_pos[:n], rho, mass, delta[fluid_only], grad_w[fluid_only],
            radial, distance[fluid_only].square(),
            (i[fluid_only], j[fluid_only]), scale,
            form=cfg.density_diffusion_form,
            eigenvalue_floor=cfg.density_diffusion_eigenvalue_floor)
        rho = (rho + step_dt * rate).clamp_min(0.1 * cfg.rho0)

    if cfg.density_regularization != "none":
        if cfg.density_regularization != "compression":
            raise ValueError(
                f"unknown density_regularization {cfg.density_regularization!r};"
                " expected 'none' or 'compression'")
        if cfg.density_renormalization:
            raise ValueError(
                "density_regularization='compression' replaces the summation "
                "density; combining it with density_renormalization would "
                "normalise an already-normalised field")
        if cfg.compression_regularization_rule not in COMPRESSION_RULES:
            raise ValueError(
                f"unknown compression_regularization_rule "
                f"{cfg.compression_regularization_rule!r}; expected one of "
                f"{COMPRESSION_RULES}")
        if cfg.compression_normalization not in COMPRESSION_NORMALIZATIONS:
            raise ValueError(
                f"unknown compression_normalization "
                f"{cfg.compression_normalization!r}; expected one of "
                f"{COMPRESSION_NORMALIZATIONS}")
        if cfg.density_diffusion > 0.0:
            raise ValueError(
                "density_regularization='compression' and density_diffusion are "
                "two different ways of obtaining the density (an overwrite and "
                "an integrated rate); pick one")
        vol_ref = all_mass / cfg.rho0
        w_self = float(cubic_spline_kernel(zero, h)[0])
        regularizer = None if state is None else state.get("compression")
        if regularizer is None:
            regularizer = CompressionRegularization(
                rule=cfg.compression_regularization_rule,
                normalization=cfg.compression_normalization)
        comp_sum = compression_summation(
            vol_ref, w_self, pairs, wij, n,
            inverse_reference_compression=(regularizer.inverse_reference_compression
                                           if cfg.compression_normalization
                                           == "reference_mean" else 1.0))
        # AverageCompression: the reduce writes the scalar *after* step 1 has
        # consumed it, exactly as the reference dynamics list does.
        written, comp_counted = average_inverse_reference_compression(comp_sum)
        regularizer.inverse_reference_compression = written
        compression = regularize_compression(
            comp_sum, cfg.compression_regularization_rule)
        rho = (compression * cfg.rho0).clamp_min(0.1 * cfg.rho0)
        if state is not None:
            state["compression"] = regularizer
            state["compression_counted"] = comp_counted

    if not fluid_pressure_clamp:
        bulk_f = cfg.rho0 * cfg.sound_speed ** 2 / cfg.gamma
        ratio_f = (rho / cfg.rho0).clamp_min(0.01)
        pressure = bulk_f * (ratio_f.pow(cfg.gamma) - 1.0)
    elif fluid_tension > 0.0:
        # Bounded tensile allowance: the free-surface clamp stays but at a small
        # negative floor, so the rarefaction half-cycle of an acoustic ringing
        # can complete (and return its energy) without the unbounded attraction
        # of the fully unclamped Tait law (tensile instability).
        bulk_f = cfg.rho0 * cfg.sound_speed ** 2 / cfg.gamma
        ratio_f = (rho / cfg.rho0).clamp_min(0.01)
        pressure = (bulk_f * (ratio_f.pow(cfg.gamma) - 1.0)
                    ).clamp_min(-fluid_tension)
    else:
        pressure = tait_pressure(rho, cfg)
    if cfg.surface_pressure_closure:
        # The closure extrapolates between fluid particles only: the wall
        # pressure is extrapolated separately below (Adami et al. eq. 11), and a
        # wall index would be out of range in the fluid-sized arrays here.
        fluid_only = (i < n) & (j < n)
        pressure = free_surface_pressure(
            pos, rho, pressure, delta[fluid_only], wij[fluid_only],
            i[fluid_only], j[fluid_only], cfg)

    if nw:
        bulk = cfg.rho0 * cfg.sound_speed**2 / cfg.gamma
        # Only fluid/wall pairs extrapolate wall pressure. Instead of selecting
        # those pairs with boolean masks (which costs 12 full pair-level copies
        # in this function), gather with a clamped index and zero the weight of
        # every non-crossing pair: identical numbers, fewer kernel launches.
        i_fluid = i < n
        crossing = i_fluid != (j < n)
        fluid_idx = torch.where(i_fluid, i, j)
        wall_idx = (torch.where(i_fluid, j, i) - n).clamp_(0, nw - 1)
        weight = torch.where(crossing, wij, torch.zeros_like(wij))
        zeros = torch.zeros(nw, dtype=pos.dtype, device=pos.device)

        # Adami et al. (2012) eq. (11) carries a body-force term next to the
        # kernel-weighted pressure average:
        #   p_w = (sum_f p_f W + sum_f rho_f (g - a_w).(r_w - r_f) W) / sum_f W
        # The walls are static (a_w = 0), so with g = (0, -gravity) the extra
        # contribution is -gravity * (y_w - y_f) * rho_f * W. Dropping it, as
        # earlier versions did, makes the wall pressure the average of the
        # neighbouring fluid pressure instead of its extrapolation to the wall
        # face, which biases the bottom row low by half a spacing.
        dy = torch.where(i_fluid, -delta[:, 1], delta[:, 1])
        body = (-cfg.gravity * dy if wall_body_term
                 else torch.zeros_like(dy))
        if wall_accel is not None:
            # Accelerating wall: Adami et al. (2012) eq. (11) is written in the
            # wall's frame, so the body term is (g - a_w).(r_w - r_f).
            if wall_accel.shape != (nw, pos.shape[1]):
                raise ValueError("wall_accel must be (wall_count, pos.shape[1])")
            if wall_accel.device != pos.device or wall_accel.dtype != pos.dtype:
                raise ValueError("wall_accel must share pos device and dtype")
            dx_wall = torch.where(i_fluid, -delta[:, 0], delta[:, 0])
            body = body - (wall_accel[wall_idx, 0] * dx_wall
                           + wall_accel[wall_idx, 1] * dy)

        def extrapolate_wall(pressure_vec, rho_vec):
            """Wall-face pressure (Adami eq. 11) and EOS density from a fluid field."""
            source = torch.cat((pressure_vec, zeros))[fluid_idx]
            if cfg.gravity != 0.0:
                source = source + torch.cat((rho_vec, zeros))[fluid_idx] * body
            numerator = torch.zeros(nw, dtype=pos.dtype, device=pos.device)
            numerator = numerator.index_add(0, wall_idx, source * weight)
            denominator = torch.zeros(nw, dtype=pos.dtype, device=pos.device)
            denominator = denominator.index_add(0, wall_idx, weight)
            p_wall = numerator / denominator.clamp_min(1.0e-30)
            rho_wall = cfg.rho0 * (p_wall / bulk + 1.0).pow(1.0 / cfg.gamma)
            if wall_pressure_clamp:
                # Production behaviour: the wall is a pressure source that can
                # only push (p_wall >= 0, hence rho_wall >= rho0). During
                # rarefaction phases this truncates half of the acoustic
                # reflection and the wall does net positive work on the fluid.
                p_wall = p_wall.clamp_min(0.0)
                rho_wall = rho_wall.clamp_min(cfg.rho0)
            return p_wall, rho_wall

        wall_pressure, wall_density = extrapolate_wall(pressure, rho)

        if cfg.boundary_consistent_density:
            # Second pass. The wall particles enter the fluid's *summation*
            # density, but they carried the nominal lattice mass, i.e. rho0 dx^2,
            # whatever pressure the fluid extrapolates onto them. Under a stiff
            # Tait law the mismatch is amplified: at c0 = 20 m/s, gamma = 7 the
            # bulk modulus is 57 kPa, so a 0.3 % density step becomes a 30 %
            # pressure step, and a hydrostatic column then supports only ~74 %
            # of its own weight at its floor (docs/force_from_fluid/README.md,
            # measured). Feeding the extrapolated wall density back into the
            # summation removes the step. The summation is linear in the masses,
            # so the correction is one index_add over the crossing pairs, not a
            # second kernel sweep.
            wall_mass_old = all_mass[n:]
            delta_mass = wall_mass_old * (wall_density / cfg.rho0) - wall_mass_old
            correction = torch.zeros(n, dtype=pos.dtype, device=pos.device)
            correction = correction.index_add(
                0, fluid_idx[crossing],
                delta_mass[wall_idx[crossing]] * wij[crossing])
            rho = (rho + correction).clamp_min(0.1 * cfg.rho0)
            pressure = tait_pressure(rho, cfg)
            # The wall face pressure is re-extrapolated from the corrected
            # fluid field, so both sides of the interface use one state.
            wall_pressure, wall_density = extrapolate_wall(pressure, rho)

        if wall_mode == "smoothed" and wall_state is not None:
            # Low-pass filter on the extrapolated wall pressure: the lag makes
            # the wall a damped (passive) reflector instead of an active
            # pressure source, and the damping extracts the acoustic energy
            # that the boundary would otherwise pump back into the fluid.
            key = "p_wall_smooth"
            prev = wall_state.get(key)
            if prev is None or prev.shape != wall_pressure.shape:
                smoothed = wall_pressure
            else:
                a_s = float(wall_smooth)
                smoothed = prev + a_s * (wall_pressure - prev)
            wall_state[key] = smoothed.detach().clone()
            wall_pressure = smoothed
            wall_density = (cfg.rho0 * (wall_pressure / bulk + 1.0)
                            .pow(1.0 / cfg.gamma)).clamp_min(cfg.rho0)
        pressure_all = torch.cat((pressure, wall_pressure))
        density_all = torch.cat((rho, wall_density))
        if wall_mode == "summation":
            # Fixed-particle boundary: the wall density is the kernel sum over
            # the fluid (plus its self term) and the wall pressure follows the
            # same Tait EOS. The response is local (no patch average, no body
            # term), so the wall behaves as a stiff local spring instead of an
            # active pressure source.
            rho_w_sum = torch.zeros(nw, dtype=pos.dtype, device=pos.device)
            rho_w_sum = rho_w_sum.index_add(
                0, wall_idx[crossing], all_mass[fluid_idx[crossing]] * wij[crossing])
            rho_w_sum = rho_w_sum + wall_mass(cfg, nw, pos.device) \
                * float(cubic_spline_kernel(torch.zeros(1, dtype=pos.dtype, device=pos.device), h)[0])
            wall_density = rho_w_sum.clamp_min(0.1 * cfg.rho0)
            wall_pressure = tait_pressure(wall_density, cfg)
            pressure_all = torch.cat((pressure, wall_pressure))
            density_all = torch.cat((rho, wall_density))
        if wall_mode == "mirror":
            # Mirror rule: the wall side of a fluid-wall pair uses the fluid
            # partner's own p and rho (Monaghan ghost reflection). The wall
            # force is then the exact mirror of the fluid-fluid force, which
            # makes the wall a perfectly elastic reflector (no net acoustic
            # work, no boundary energy pumping). The extrapolated wall
            # pressure is still computed above for load reporting.
            fidx2 = fluid_idx.clamp(0, n - 1)
            pressure_all = torch.cat((pressure, pressure[fidx2]))
            density_all = torch.cat((rho, rho[fidx2]))
    else:
        pressure_all, density_all = pressure, rho

    if nw:
        if wall_vel is None:
            wall_speed = torch.zeros((nw, pos.shape[1]), dtype=pos.dtype,
                                     device=pos.device)
        else:
            if wall_vel.shape != (nw, pos.shape[1]):
                raise ValueError("wall_vel must be (wall_count, pos.shape[1])")
            if wall_vel.device != pos.device or wall_vel.dtype != pos.dtype:
                raise ValueError("wall_vel must share pos device and dtype")
            wall_speed = wall_vel
        if wall_plane_y is not None and cfg.wall_friction > 0.:
            if wall_plane_y.shape != (nw,):
                raise ValueError("wall_plane_y must give one plane ordinate per wall site")
            # Fit u_x(y) = U_wall + slope * (y - y_plane) at each ghost.
            # NaN marks bodies and end walls that retain their supplied velocity.
            selected = crossing & torch.isfinite(wall_plane_y[wall_idx])
            f, g = fluid_idx[selected], wall_idx[selected]
            d = pos[f, 1] - wall_plane_y[g]
            ghost_depth = wall[g, 1] - wall_plane_y[g]
            w = wij[selected] * (d * ghost_depth < 0)
            numerator = zeros.index_add(0, g, w * d * (vel[f, 0] - wall_speed[g, 0]))
            moment = zeros.index_add(0, g, w * d.square())
            # Limit amplification when the only wet sample grazes the plane.
            floor = zeros.index_add(0, g, w) * (0.1 * cfg.dx)**2
            slope = numerator / torch.maximum(moment, floor).clamp_min(torch.finfo(pos.dtype).tiny)
            wall_speed = wall_speed.clone()
            wall_speed[:, 0] += slope * (wall[:, 1] - wall_plane_y).nan_to_num()
        all_vel = torch.cat((vel, wall_speed))
    else:
        all_vel = vel

    fw_pairs = (i < n) & (j >= n) if nw else None
    pressure_term = (pressure_all[i] / density_all[i].square()
                     + pressure_all[j] / density_all[j].square())
    grad_w_eff = grad_w
    if wall_normal_only and nw:
        # Free-slip rigid wall: the pressure force must be normal to the wall
        # face. The kernel gradient of a fluid-wall pair has a tangential
        # component (the pair is offset along the wall); with a wall pressure
        # that varies along the wall (hydrostatic load under a pile), the
        # tangential components no longer cancel and the wall does net work on
        # the tangential surge motion. Project the fluid-wall kernel gradient
        # onto the wall normal.
        n_hat = wall_normals[wall_idx[fw_pairs]]  # (n_fw, D) unit normals
        gw = grad_w[fw_pairs]
        proj = (gw * n_hat).sum(dim=1, keepdim=True) * n_hat
        grad_w_eff = grad_w.clone()
        grad_w_eff[fw_pairs] = proj
    pair_pressure = pressure_term[:, None] * grad_w_eff

    acc = torch.zeros((n + nw, pos.shape[1]), dtype=pos.dtype, device=pos.device)
    acc = acc.index_add(0, i, -all_mass[j, None] * pair_pressure)
    acc = acc.index_add(0, j, all_mass[i, None] * pair_pressure)
    acc_pressure = acc[:n]

    # ``split=True`` additionally reports, per wall particle, the force the
    # fluid exerts on it (Newton's third law applied to the very same pair
    # term above). This is the "force from fluid" the FSI coupling needs and
    # what :mod:`tensorsph.force_from_fluid` audits; it is computed only when
    # asked for, so no published number moves.
    wall_loads = None
    if split:
        wall_reaction = torch.zeros((nw, pos.shape[1]), dtype=pos.dtype,
                                    device=pos.device)
        face_pressure = torch.zeros(nw, dtype=pos.dtype, device=pos.device)
        if nw:
            # ``acc`` above is a per-unit-mass acceleration, so the force on the
            # fluid side of a crossing pair is ``m_i * acc``; Newton's third law
            # then gives the force on the wall particle as
            # ``m_i m_j (p_i/rho_i^2 + p_j/rho_j^2) gradW`` (sign flipped).
            pair_mass = all_mass[i] * all_mass[j]
            sign = torch.where(i_fluid, -1.0, 1.0).to(pos.dtype)
            wall_reaction = wall_reaction.index_add(
                0, wall_idx,
                (-sign[:, None] * pair_mass[:, None] * pair_pressure
                 * crossing[:, None].to(pos.dtype)))

    # Viscosity acts on fluid-fluid pairs and, when a no-slip wall is asked
    # for, on fluid-wall pairs with a blend factor. Wall-wall pairs never
    # contribute (the wall is static), so the mask only has to separate
    # fluid-fluid from fluid-wall.
    fluid_pair = (i < n) & (j < n)
    if nu_field is None:
        visc_nu = cfg.viscosity
    else:
        nu_pad = torch.cat((nu_field, nu_field.new_zeros(nw)))
        visc_nu = torch.where(
            fluid_pair,
            0.5 * (nu_pad[i] + nu_pad[j]),
            torch.where(i < n, nu_pad[i], nu_pad[j]))
    if nw and cfg.wall_friction > 0.0:
        crossing = torch.logical_xor(i < n, j < n)
        blend = (fluid_pair.to(pos.dtype)
                 + cfg.wall_friction * crossing.to(pos.dtype))
        visc_scale = (VISCOUS_LAPLACIAN_FACTOR * visc_nu * blend)[:, None]
    elif nw:
        visc_scale = (VISCOUS_LAPLACIAN_FACTOR * visc_nu
                      * fluid_pair.to(pos.dtype))[:, None]
    else:
        visc_scale = VISCOUS_LAPLACIAN_FACTOR * visc_nu
        if nu_field is not None:
            visc_scale = visc_scale[:, None]
    dv = all_vel[i] - all_vel[j]
    denom = distance.square() + 0.01 * h * h
    laplace_weight = torch.relu(-(delta * grad_w).sum(dim=1)) / denom
    visc_i = (-visc_scale * dv
              * (all_mass[j] / density_all[j] * laplace_weight)[:, None])
    visc_j = (visc_scale * dv
              * (all_mass[i] / density_all[i] * laplace_weight)[:, None])
    acc_visc = torch.zeros((n + nw, pos.shape[1]), dtype=pos.dtype,
                           device=pos.device)
    acc_visc = acc_visc.index_add(0, i, visc_i)
    acc_visc = acc_visc.index_add(0, j, visc_j)

    if split and nw and cfg.wall_friction > 0.0:
        # A no-slip wall also exchanges momentum by friction; it belongs to the
        # force from fluid, otherwise the budget below would show a leak that
        # is really a term the caller forgot to count.
        visc_fluid = torch.where(i_fluid[:, None], visc_i, visc_j)
        fluid_mass = torch.where(i_fluid, all_mass[i], all_mass[j])
        wall_reaction = wall_reaction.index_add(
            0, wall_idx,
            -visc_fluid * fluid_mass[:, None] * crossing[:, None].to(pos.dtype))

    # Surface tension (CSF model) - only if coefficient > 0
    acc_st_total = torch.zeros((n, pos.shape[1]), dtype=pos.dtype, device=pos.device)
    if cfg.surface_tension_coefficient > 0.0:
        from .surface_tension import compute_surface_tension_force
        # Use fluid-only pairs for surface tension (wall particles don't have surface)
        fluid_mask = (i < n) & (j < n)
        if fluid_mask.any():
            fluid_pairs = pairs[fluid_mask]
            acc_st_total = compute_surface_tension_force(
                pos, rho, mass, fluid_pairs, cfg, wall=wall)

    acc_total = acc_pressure + acc_visc[:n] + acc_st_total + gravity
    if split:
        if nw:
            face_pressure = wall_pressure
        wall_loads = {"reaction": wall_reaction, "face_pressure": face_pressure}
        return rho, pressure, acc_total, wall_loads
    return rho, pressure, acc_total


