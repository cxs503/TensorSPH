import torch

from tensorsph.wcsph.dynamic_boundary_3d import dynamic_boundary_rhs_3d


def test_periodic_pair_compresses_and_conserves_momentum():
    p=torch.tensor([[.05,0.,0.],[1.95,0.,0.]],dtype=torch.float64)
    m=p.new_tensor([5.,8.])
    rho=p.new_tensor([1025.,1025.])
    v=p.new_tensor([[-1.,0.,0.],[0.,0.,0.]])
    pairs=torch.tensor([[0,1]])
    params=dict(h=.28,rho0=1025.,sound_speed=70.,gravity=0.,horizontal_periods=(2.,2.))
    dr,a=dynamic_boundary_rhs_3d(p,v,m,rho,pairs,2,**params)
    assert (dr > 0.).all() and a[0,0] > 0
    torch.testing.assert_close((a*m[:,None]).sum(0),torch.zeros_like(p[0]))
    torch.testing.assert_close(dr[0]/m[1],dr[1]/m[0])
    dr2,a2=dynamic_boundary_rhs_3d(p,v+3,m,rho,pairs.flip(1),1,**params)
    torch.testing.assert_close(a[:1],a2)
    torch.testing.assert_close(dr,dr2)


def test_diffusion_preserves_hydrostatics_and_relaxes_excess_interior_density():
    p=torch.tensor([[0.,-.3,0.],[0.,-.5,0.]],dtype=torch.float64)
    m=p.new_full((2,),8.)
    pairs=torch.tensor([[0,1]])
    vel=torch.zeros_like(p)
    rho=1025.*(1.+7*9.81*(-p[:,1])/70**2).pow(1./7.)
    params=dict(h=.28,rho0=1025.,sound_speed=70.,gravity=9.81,horizontal_periods=(2.,2.))
    rate,_=dynamic_boundary_rhs_3d(p,vel,m,rho,pairs,2,**params)
    torch.testing.assert_close(rate,torch.zeros_like(rate),atol=1e-9,rtol=0.)
    rho[0]+=2.
    mixed,_=dynamic_boundary_rhs_3d(p,vel,m,rho,pairs,2,**params)
    assert mixed[0] < 0 and mixed[1] > 0
    wall,_=dynamic_boundary_rhs_3d(p,vel,m,rho,pairs,1,**params)
    torch.testing.assert_close(wall,torch.zeros_like(rate))
