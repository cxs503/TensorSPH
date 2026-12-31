"""Independent analytic radial Jacobian regression for issue #1330."""
import math
import pytest
import torch
from tensorsph.wcsph.kernels import kernel_pairs

def reference(x,h,d,kind,eta):
    x=x.double(); h=float(h); q=math.sqrt(float(x@x)+eta**2)/h
    a=(1/120,7/(478*math.pi),1/(120*math.pi))[d-1] if kind=='quintic' else math.pi**(-d/2)
    if q>=3: R=Rp=0.
    elif q==0: R=-120. if kind=='quintic' else -2.; Rp=0.
    else:
        if kind=='gaussian':
            fp=-2*q*math.exp(-q*q); fpp=(4*q*q-2)*math.exp(-q*q)
        else:
            fp=sum(-5*c*max(k-q,0)**4 for k,c in ((3,1),(2,-6),(1,15)))
            fpp=sum(20*c*max(k-q,0)**3 for k,c in ((3,1),(2,-6),(1,15)))
        R=fp/q; Rp=(fpp-R)/q
    J=a*(R*torch.eye(d,dtype=torch.float64)+(Rp/q if q else 0.)*torch.outer(x/h,x/h))
    H=a*(-(d+2)*R-q*Rp)*x/h
    return J,H

@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("d",[1,2,3])
@pytest.mark.parametrize("kind",["quintic","gaussian"])
@pytest.mark.parametrize("eta",[0.,.03125])
@pytest.mark.parametrize("variable",[False,True])
def test_pair_gradient_jacobian(dtype,d,kind,eta,variable):
    hs=torch.tensor([.125,.25,.5,1.,2.,4.] if variable else [1.]*6,dtype=dtype)
    h=hs.clone() if variable else hs[0].clone()
    direction=torch.arange(1,d+1,dtype=dtype); direction/=direction.norm()
    x=torch.tensor([0.,.05,.7,1.3,2.5,3.2],dtype=dtype)[:,None]*hs[:,None]*direction
    tol=3e-6 if dtype==torch.float32 else 1e-12
    J,K=torch.autograd.functional.jacobian(lambda z,s:kernel_pairs(z,s,d,kind,eta)[1],(x,h))
    assert torch.isfinite(J).all() and torch.isfinite(K).all()
    jd=J.double().clone(); kd=K.double().clone()
    for i in range(6):
        ref,href=reference(x[i],hs[i],d,kind,eta)
        scale=float(hs[i])**(d+2)
        assert (jd[i,:,i,:]*scale-ref).abs().max()<tol
        assert ((kd[i,:,i] if variable else kd[i])*scale-href).abs().max()<tol
        jd[i,:,i,:]=0
        if variable: kd[i,:,i]=0
    assert jd.abs().max()<tol
    if variable: assert kd.abs().max()<tol
