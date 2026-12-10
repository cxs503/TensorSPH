import pytest
import torch

from tensorsph.dam_break_3d import DamBreak3DConfig, rhs_3d


def test_wall_damping_and_reaction_in_moving_frame():
    config = DamBreak3DConfig(dx=.2, gravity=0., viscosity=0.,
                              wall_friction=0., surface_pressure_closure=False)
    pos = torch.tensor([[.12, 0., 0.]], dtype=torch.float64)
    wall = torch.zeros_like(pos)
    mass = pos.new_tensor([5.])
    vel = torch.zeros_like(pos)
    speed = pos.new_tensor([[1., 0., 0.]])

    def evaluate(v, wall_v=None):
        return rhs_3d(pos, v, mass, config, wall=wall, wall_velocity=wall_v,
                      artificial_viscosity_alpha=.08, return_wall_force=True)[2:]

    quiet, _ = evaluate(vel)
    moving, reaction = evaluate(vel, speed)
    assert moving[0, 0] > quiet[0, 0]
    torch.testing.assert_close(moving * mass[:, None] + reaction, vel)
    torch.testing.assert_close(evaluate(speed, 2*speed)[0], moving)
    torch.testing.assert_close(evaluate(vel, -speed)[0], quiet)
    with pytest.raises(ValueError, match="wall_velocity"):
        evaluate(vel, speed[:, :1])
