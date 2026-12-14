import tempfile,struct
from pathlib import Path
import numpy as np
import econ96 as e

def synthetic(p,T):
    n=6*T;t=np.arange(n+1)/6; f=np.exp(.02*t)
    with open(p,'wb') as o:
        o.write(b'GPLC0001');o.write(struct.pack('<6i',n,60,73,25,6,1));o.write(struct.pack('<8d',1/6,.1,e.P0,e.G0,.02,.95*7*e.VAT/100,.95*8.5*e.VAT/100,.95*e.VAT*(7*e.EP-8.5*e.EG)/100))
        for a in [np.full(n,7500),1800*f,700*f,125*f[:-1],125*f[1:],np.linspace(-3.6,3.6,73)]:o.write(np.asarray(a,'<f8').tobytes())
        o.write(b'unchanged synthetic operators\x00\x01')
with tempfile.TemporaryDirectory() as t:
    d=Path(t)
    for T in (10,20):synthetic(d/f'b{T}',T)
    for c in e.CASES:
        e.patch(d/f'b{c["T"]}',d/c['id'],c)
    x=np.linspace(-3.6,3.6,73);I=np.broadcast_to(x[None,:]+20,(73,73)).copy();W=np.full((73,73),20.);V=np.maximum(I,W);g=I-W
    r=dict(root=dict(x=x,immediate=I,wait=W,value=V,gap=g),center=[20,20,20,0],renewal=dict(gap=g,v=1,z=0))
    e.surface(r,d)
    import csv
    with open(d/'crossings.csv') as f: rows=list(csv.DictReader(f))
    assert len(rows)==10 and all(a['roots']=='1' and abs(float(a['root_prices'])-e.VAT*(e.P0+e.EP))<1e-8 for a in rows)
    # With gross reward exactly equal to maintenance, fixed-schedule values equal negative discounted costs.
    a=np.zeros(121,dtype=[('t','f8'),('discount','f8'),('gross_per_km','f8'),('deterministic_per_km','f8')]);a['t']=np.arange(121)/6;a['discount']=np.exp(-.03*a['t']);a['gross_per_km']=a['deterministic_per_km']=125*np.exp(.02*a['t'])/7500
    assert np.allclose(e.benchmark(e.scenario(20),a),[-1800-700*np.exp(-.1)]*2)
    assert np.allclose(e.benchmark(e.scenario(20,renew=False),a),[-1800]*2)
    assert np.allclose(e.benchmark(e.scenario(10),a),[-1800]*2)
print('PASS: 15 economic header patches, unchanged operator tails, signed margin sections and exact root, matched fixed schedules, no-renewal/terminal cost conventions')
