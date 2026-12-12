import pytest
import torch

from tensorsph.dam_break_3d import DamBreak3DConfig, _mass_3d, rhs_3d, validate_case


@pytest.mark.parametrize("kernel", ["cubic", "wendland_c2"])
def test_fluid_and_wall_across_seam_match_open_copies(kernel):
    cfg = DamBreak3DConfig(dx=.2, h_factor=1.4, kernel_3d=kernel, wall_friction=.1)
    p = torch.tensor([[.04, -.3, .1], [.18, -.21, .1]], dtype=torch.float64)
    w = p.new_tensor([[-.12, -.5, .1]])
    v = p.new_tensor([[-.8, .1, .1], [.4, -.7, .2]])
    m = p.new_tensor([32., 30.])
    def evaluate(pos, wall, **kwargs):
        return rhs_3d(pos, v, m, cfg, wall=wall, return_wall_force=True,
                      artificial_viscosity_alpha=.08, **kwargs)
    reference = evaluate(p, w)
    shifted = w + w.new_tensor([3., 0., 0.])
    pairs = torch.tensor([[0, 1], [0, 2], [1, 2]])
    for supplied in [None, pairs]:
        result = evaluate(p, shifted, periodic_box=(3., 0., 0.), pairs=supplied)
        for expected, actual in zip(reference, result):
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-9)


@pytest.mark.parametrize("kernel", ["cubic", "wendland_c2"])
def test_calibrated_uniform_lattice_density_and_force(kernel):
    dx = .2
    n = 7
    cfg = DamBreak3DConfig(dx=dx, gravity=0., h_factor=1.4, kernel_3d=kernel,
                           surface_pressure_closure=False)
    x = (torch.arange(n, dtype=torch.float64) + .5)*dx
    pos = torch.cartesian_prod(x, x, x)
    m = pos.new_full((len(pos),), _mass_3d(dx, cfg.h_factor, cfg.rho0, True, kernel))
    rho, _, acc = rhs_3d(pos, torch.zeros_like(pos), m, cfg, periodic_box=(n*dx,)*3)
    torch.testing.assert_close(rho, torch.full_like(rho, cfg.rho0))
    torch.testing.assert_close(acc, torch.zeros_like(acc), rtol=0., atol=1e-8)


def test_acoustic_viscosity_conserves_momentum_and_dissipates():
    cfg = DamBreak3DConfig(dx=.2, gravity=0., kernel_3d="wendland_c2")
    p = torch.tensor([[0., 0., 0.], [.2, 0., 0.]], dtype=torch.float64)
    m = p.new_tensor([4., 7.])
    v = p.new_tensor([[1., 0., 0.], [-.2, 0., 0.]])
    def increment(vel):
        return (rhs_3d(p, vel, m, cfg, artificial_viscosity_alpha=.1)[2]
                - rhs_3d(p, vel, m, cfg)[2])
    force = m[:, None]*increment(v)
    torch.testing.assert_close(force.sum(0), p.new_zeros(3))
    assert (force*v).sum() < 0
    torch.testing.assert_close(increment(-v), torch.zeros_like(p))


def test_invalid_parameters_raise():
    cfg = DamBreak3DConfig(dx=.2)
    p = torch.zeros(2, 3)
    for box in ((1., 1.), (1., -1., 3.), (1., float("nan"), 3.), (3., 3., 3.), (.1, 0., 3.)):
        with pytest.raises(ValueError, match="periodic|open vertical"):
            rhs_3d(p, p, torch.ones(2), cfg, periodic_box=box)
    with pytest.raises(ValueError, match="artificial_viscosity"):
        rhs_3d(p, p, torch.ones(2), cfg, artificial_viscosity_alpha=-1.)
    with pytest.raises(ValueError, match="kernel"):
        validate_case(DamBreak3DConfig(kernel_3d="unknown"))

def test_checkpoints_identify_wendland_and_recognize_historical_cubic():
    from tensorsph.kleefsman_obstacle_3d import Kleefsman3DConfig, checkpoint_fingerprint

    legacy = checkpoint_fingerprint(Kleefsman3DConfig())
    assert "kernel_3d" not in legacy
    wendland = checkpoint_fingerprint(Kleefsman3DConfig(kernel_3d="wendland_c2"))
    assert wendland == {**legacy, "kernel_3d": "wendland_c2"}


def test_periodic_native_initializer_balances_all_layers():
    from tensorsph.freesurface.hydrostatic_column3 import equilibrate_periodic_column

    cfg = DamBreak3DConfig(dx=.8, h_factor=1.4, rho0=1025., sound_speed=70., kernel_3d="wendland_c2")
    z, mass, diagnostics = equilibrate_periodic_column(cfg, 5)
    assert z[-1] == -.5 * cfg.dx
    assert (mass > 0).all()
    assert diagnostics["initial_max_accel_m_s2"] > .1
    assert diagnostics["final_max_accel_m_s2"] < 1.e-7
