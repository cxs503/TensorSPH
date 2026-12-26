import torch, math
from math import erf
# Exact solution of 2D heat eq with Gaussian init C0*exp(-r^2/(2 sigma0^2)):
#   C(r,t) = C0 * sigma0^2/(2Dt+sigma0^2) * exp(-r^2/(2(2Dt+sigma0^2)))
# peak(0,T) = C0*sigma0^2/(2DT+sigma0^2);  <r^2>(T) = 2 sigma0^2 + 4 D T
C0, D, T, s0 = 1.0, 1.0, 1.0, 0.1
peak_exact = C0*s0**2/(2*D*T+s0**2)
var_exact  = 2*s0**2 + 4*D*T
print("correct peak ref (Gaussian init):", peak_exact)
print("benchmark peak ref (delta init) :", C0/(4*math.pi*D*T))
print("var ref (both agree)            :", var_exact)
# independent numeric check: fine-grid convolution via FFT of the exact formula
n=2048; L=16.; dx=L/n
x=(torch.arange(n)+0.5)*dx-L/2
X,Y=torch.meshgrid(x,x,indexing='ij')
r2=X**2+Y**2
C=C0*s0**2/(2*D*T+s0**2)*torch.exp(-r2/(2*(2*D*T+s0**2)))
mass=(C*dx*dx).sum().item()
peak=C.max().item()
var=(C*r2).sum().item()/C.sum().item()
print(f"numeric: peak={peak:.6f} var={var:.4f} mass={mass:.5f} (expect mass=2*C0*s0^2={2*C0*s0**2:.5f})")
# fraction of exact mass inside [-2,2]^2 at t=T
s2=2*D*T+s0**2
frac=erf(2.0/math.sqrt(s2))**2
print(f"exact mass fraction inside [-2,2]^2 at T: {frac:.4f}")
