"""Analytic full position/h Hessian of the production pair kernel, away from cutoff."""
import math
import pytest
import torch
from tensorsph.wcsph.kernels import kernel_pairs


def analytic(x, h, d, kind, eta):
    x = x.double() / h
    q = math.sqrt(float(x @ x) + (eta/h)**2)
    a = (1/120, 7/(478*math.pi), 1/(120*math.pi))[d-1] if kind == 'quintic' else math.pi**(-d/2)
    if q >= 3:
        f = fp = fpp = 0.
    elif kind == 'gaussian':
        f = math.exp(-q*q); fp = -2*q*f; fpp = (4*q*q-2)*f
    else:
        terms = ((3,1),(2,-6),(1,15))
        f = sum(c*max(k-q,0)**5 for k,c in terms)
        fp = sum(-5*c*max(k-q,0)**4 for k,c in terms)
        fpp = sum(20*c*max(k-q,0)**3 for k,c in terms)
    R = fp/q if q else fpp
    xx = a*(R*torch.eye(d,dtype=torch.float64) + ((fpp-R)/q**2 if q else 0.)*torch.outer(x,x))
    xh = a*(-(d+1)*R-fpp)*x
    hh = a*(d*(d+1)*f+2*(d+1)*q*fp+q*q*fpp)
    return xx, xh, hh


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('d',[1,2,3])
@pytest.mark.parametrize('kind',['quintic','gaussian'])
@pytest.mark.parametrize('eta',[0.,.03125])
@pytest.mark.parametrize('variable',[False,True])
def test_full_hessian(dtype,d,kind,eta,variable):
    hs=torch.tensor([.25,.5,1.,2.,4.] if variable else [1.]*5,dtype=dtype)
    h=hs.clone() if variable else hs[0].clone()
    direction=torch.arange(1,d+1,dtype=dtype); direction/=direction.norm()
    x=torch.tensor([0.,.2,1.4,2.6,3.2],dtype=dtype)[:,None]*hs[:,None]*direction
    tol=3e-6 if dtype==torch.float32 else 1e-12
    ((xx,xh),(hx,hh))=torch.autograd.functional.hessian(lambda z,s:kernel_pairs(z,s,d,kind,eta)[0].sum(),(x,h))
    assert all(t.isfinite().all() for t in (xx,xh,hx,hh))
    ex=torch.zeros_like(xx,dtype=torch.float64); eh=torch.zeros_like(xh,dtype=torch.float64); es=torch.zeros_like(hh,dtype=torch.float64)
    for i in range(len(hs)):
        hi=float(hs[i]); a,b,c=analytic(x[i],hi,d,kind,eta); scale=hi**(d+2)
        ex[i,:,i,:]=a/scale
        if variable:
            eh[i,:,i]=b/scale; es[i,i]=c/scale
        else:
            eh[i,:]=b/scale; es+=c/scale
    scales=hs.double().pow(d+2)
    errx=((xx.double()-ex)*scales[:,None,None,None]).abs().max()
    errh=((xh.double()-eh)*scales.reshape((-1,)+(1,)*(xh.ndim-1))).abs().max()
    errt=((hx.double()-(eh.permute(2,0,1) if variable else eh))* (scales[:,None,None] if variable else 1.)).abs().max()
    errs=((hh.double()-es)*(scales[:,None] if variable else 1.)).abs().max()
    assert max(errx,errh,errt,errs)<tol,(errx,errh,errt,errs)
    print(f'METRIC {dtype} {d} {kind} {eta} {variable} {errx:.16g} {errh:.16g} {errt:.16g} {errs:.16g}')
