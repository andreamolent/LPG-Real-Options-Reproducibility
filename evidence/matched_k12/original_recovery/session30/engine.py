"""Session29 spatial engine reused; only branch-integral cubature changes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'session29'))
from hybrid import ProjectedEnergy
from projected import group
from integral_rules import row_rule,bridge_rule,bridge_safe
import numpy as np
class Energy30(ProjectedEnergy):
    def __init__(self,p,N,h,v0=1.,K=96,vmax=48.,L=32,prune=1e-10,rule='row2'):
        super().__init__(p,N,h,v0,K,vmax,L,prune)
        self.rule=rule; self.cubatures=[];self.bridge_diag=[]
        for v,(U,I,d) in zip(([v0],self.g),(self.root,self.regular)):
            if rule=='affine': rules=[(I,U)]
            elif rule=='row2': rules,deficit=row_rule(v,U,I,p,h)
            elif rule=='bridge_safe':
                rules,diag=bridge_safe(v,self.g,U,I,p,h); self.bridge_diag.append(diag)
            elif rule=='bridge2':
                Ub,rules,diag=bridge_rule(v,self.g,p,h); self.bridge_diag.append(diag)
                if prune!=0: raise ValueError('bridge2 requires prune=0')
            else: raise ValueError(rule)
            self.cubatures.append(rules)
        imax=max(float(I[U>0].max()) for rules in self.cubatures for I,U in rules if np.any(U>0))
        self.igrid=imax*np.linspace(0,1,L+1)**2; self.groups=[]
        for rules in self.cubatures:
            gs={}
            for I,U in rules:
                for iv,A in group(U,I,self.igrid): gs[iv]=gs[iv]+A if iv in gs else A
            self.groups.append(sorted(gs.items()))
    def transforms(self,u,w,z,grouped=True):
        if grouped: return super().transforms(u,w,z,True)
        p=self.p;q=.5*(u*u*p.a*p.a+2*u*w*p.rho*p.a*p.c+w*w*p.c*p.c)
        fac=np.exp(self.h*(u*p.mux+w*p.muy+.5*u*u*p.b*p.b)); a=np.ones(1)
        for n in range(self.N):
            A=sum(U*np.exp(q*np.where(U>0,I,0)) for I,U in self.cubatures[int(n>0)])
            a=a@A*fac
        return float(a@np.exp(z*self.g))
