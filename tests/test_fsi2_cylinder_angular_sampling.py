import math

import pytest
import torch

from tensorsph.fsi2_turek_hron import FSI2Case,boundary_force_from_pressure,cylinder_surface_geometry


def test_native_ring_and_high_harmonic_alias_on_refined_observation_grid():
    case=FSI2Case(dx=.02)
    native,_,_=cylinder_surface_geometry(case)
    n=len(native)
    assert n==16
    for count in (n,2*n,4*n):
        pos,normals,arc=cylinder_surface_geometry(case,station_count=count)
        if count==n:
            torch.testing.assert_close(pos,native,rtol=0,atol=0)
        theta=torch.atan2(normals[:,1],normals[:,0])
        # A true first harmonic plus an orthogonal (n-1) harmonic.
        p=7+2*torch.cos(theta)+3*torch.sin(theta)+4*torch.cos((n-1)*theta)
        force=boundary_force_from_pressure(p,normals,arc).sum(0)
        expected=-math.pi*case.cylinder_d/2*torch.tensor([6 if count==n else 2,3],dtype=force.dtype)
        torch.testing.assert_close(force,expected,rtol=0,atol=1e-13)
    for invalid in (True,2,3.5):
        with pytest.raises(ValueError):
            cylinder_surface_geometry(case,station_count=invalid)


def test_time_weighted_drag_covariance_for_opposing_affine_loads():
    import numpy as np
    from benchmarks.xval_fsi2.verify_cylinder_angular_sampling import drag_variance

    t=np.array([0.,.1,.7,1.])
    h=dict(t=t,drag=-t+7,body_drag_fit=t+3,drag_viscous=2*t-8,beam_drag_friction=0*t)
    result=drag_variance(h)
    assert result["variance_N2_per_m2"]==pytest.approx(9/12)
    assert result["shares"]==pytest.approx(dict(cylinder_pressure=2/3,beam_pressure=-1/3,
                                                beam_viscous=0.,cylinder_viscous=2/3))
