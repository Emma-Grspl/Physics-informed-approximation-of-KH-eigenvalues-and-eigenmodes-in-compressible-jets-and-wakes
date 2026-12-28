"""Fresh matched architecture; historical state tensors are never loaded."""
import sys
from pathlib import Path
import code
code.__path__=[str(Path(__file__).resolve().parent/'runtime/code')]
import torch
from torch import nn
from code.models.global_kh_pinn import GlobalKHPINN,multiplied_pressure_residual,asymptotic_robin_residual
from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1

class B0(GlobalKHPINN):
    """Same enriched LINEAR expert as C41's model_new, excluding hardcoded RNG."""
    def __init__(self):
        super().__init__(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999)
        self.spatial_adapter=nn.Sequential(nn.Linear(104,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
        nn.init.zeros_(self.spatial_adapter[-1].weight);nn.init.zeros_(self.spatial_adapter[-1].bias)
    def normalize_parameters(self,M,alpha):
        return torch.cat((2*M/1.493-1,2*(alpha-.001)/(.15-.001)-1),dim=-1)
    def eigenvalue(self,M,alpha):
        o=self.spectral_head(self.encode(M,alpha))
        return 1.+.3*o[...,0:1],.05*torch.nn.functional.softplus(o[...,1:2])+1e-10
    def mode(self,M,alpha,y):
        pr,pi=super().mode(M,alpha,y)
        z=self.encode(M,alpha);u=torch.tanh(y).square();t=(y/self.y_extent).square()
        fs=[u,t,torch.exp(-y.square()/4),torch.exp(-y.square()/16)]
        fs.extend(torch.cos(k*torch.pi*y/self.y_extent) for k in (1,2,4,8))
        corr=self.spatial_adapter(torch.cat([z,*fs],dim=-1))
        gauge=torch.as_tensor(self.gauge_y,dtype=y.dtype,device=y.device)
        factor=(u-torch.tanh(gauge).square())*torch.exp(-y.square()/36)*(alpha/.15).square()
        return pr+factor*corr[...,0:1],pi+factor*corr[...,1:2]

class B1(GlobalKHPINN):
    """Same B1 backbone and smoothstep Ci-only second affine row; fit both from scratch."""
    def __init__(self):
        super().__init__(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999)
        last=self.spectral_head.net[-1]
        self.local_ci=nn.Linear(last.in_features,1)
        with torch.no_grad():
            self.local_ci.weight.copy_(last.weight[1:2]);self.local_ci.bias.copy_(last.bias[1:2])
    def eigenvalue(self,M,alpha):
        h=self.spectral_head.net[:-1](self.encode(M,alpha));u=self.spectral_head.net[-1](h);v=self.local_ci(h)
        t=((M-1.)/.25).clamp(0.,1.);g=t*t*(3.-2.*t)
        ci=torch.where(g==0,u[...,1:2],torch.where(g==1,v,(1.-g)*u[...,1:2]+g*v))
        return u[...,0:1],ci

def fresh(name,seed,e):
    torch.manual_seed(seed+e)
    if name=='A27':
        assert e==0
        m=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998)
        assert sum(p.numel() for p in m.parameters())==189924
    else:m=B0() if e==0 else B1()
    return m.to(dtype=torch.float64,device='cpu')

def digest(m):
    import hashlib
    h=hashlib.sha256()
    for k,t in sorted(m.state_dict().items()):
        v=t.detach().cpu().contiguous()
        h.update(str((k,str(v.dtype),tuple(v.shape))).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()
