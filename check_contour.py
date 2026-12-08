"""Independent check: F(Omega) = int dx e^{-i Omega (x - i d)} W(x - i d), W = -1/(4 pi^2 sigma2),
contour shifted into the lower half plane (no subtraction, no tail formula)."""
import numpy as np, json
from scipy import integrate
def sig_acc(a): return lambda z: (4/a**2)*np.sinh(a*z/2)**2
def sig_circ(R,v):
    g=1/np.sqrt(1-v**2); wc=v/R
    return lambda z: (g*z)**2 - 4*R**2*np.sin(wc*g*z/2)**2
def F(Om, s2, d=0.3, X=4000.0):
    def re(x):
        z=x-1j*d; return (np.exp(-1j*Om*z)*(-1/(4*np.pi**2*s2(z)))).real
    v1,_=integrate.quad(re,-X,X,limit=20000,epsabs=1e-13)
    return v1
res=json.load(open('results.json'))
out=[]
print('accel a=1:', F(1.0,sig_acc(1.0)), 'exact', 1/(2*np.pi*np.expm1(2*np.pi)))
for r in res['E3_rates']:
    if r['kind']=='circular':
        f=F(1.0,sig_circ(r['radius'],r['v']))
        out.append((r['v'],r['a'],r['rate'],f,abs(f-r['rate'])/r['rate']))
        print(r['v'],r['a'],'subtraction',r['rate'],'contour',f,'rel',abs(f-r['rate'])/r['rate'])
json.dump(out,open('check_contour.json','w'))
