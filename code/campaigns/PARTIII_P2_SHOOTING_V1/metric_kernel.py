"""Pure scoring functions copied from the frozen P2 direct worker; no model/file access."""
import numpy as np
Y=np.linspace(-15.,15.,751)
Y241=np.linspace(-12.,12.,241)

def overlap(u,v):
    den = np.linalg.norm(u)*np.linalg.norm(v)
    return float(np.clip(abs(np.vdot(u,v))/den,0,1)) if den > 0 and np.isfinite(den) else np.nan

def modal_grid(p,q,r,t,y,threshold):
    mask = abs(r) > .02*threshold
    result = dict(mask_n=int(mask.sum()),p_rel=np.nan,p_overlap=np.nan,q_rel=np.nan,q_overlap=np.nan,modal=False)
    if mask.sum() < 32 or not np.isfinite(p).all() or not np.isfinite(q[mask]).all():
        return result
    u,v = p[mask],r[mask]
    a,b = q[mask],t[mask]
    if min(np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(a),np.linalg.norm(b)) <= 0:
        return result
    scale = np.vdot(u,v)/np.vdot(u,u)
    result.update(p_rel=float(np.linalg.norm(scale*u-v)/np.linalg.norm(v)),p_overlap=overlap(u,v),q_rel=float(np.linalg.norm(scale*a-b)/np.linalg.norm(b)),q_overlap=overlap(a,b))
    result['modal'] = bool(result['p_rel'] <= .35 and result['p_overlap'] >= .9 and result['q_overlap'] >= .8)
    return result

def interpolate(v):
    return np.interp(Y241,Y,v.real)+1j*np.interp(Y241,Y,v.imag)

def spectral(c,cr,ci,alpha):
    valid = bool(np.isfinite(c))
    dr = abs(c.real-cr) if valid else np.nan
    di = abs(c.imag-ci) if valid else np.nan
    result = dict(cr_pred=c.real,ci_pred=c.imag,cr_ref=cr,ci_ref=ci,cr_abs=dr,ci_abs=di,cr_reg=dr/max(abs(cr),.05),ci_reg=di/max(abs(ci),.05),omega_i_abs=alpha*di)
    result['spectral'] = bool(valid and c.imag > 0 and dr <= .01 and di <= .01 and result['cr_reg'] <= .1 and result['ci_reg'] <= .1 and result['omega_i_abs'] <= .002)
    return result

def score_one(c,p,q,ref,alpha,sc):
    cr,ci,r,t = ref
    result = spectral(c,cr,ci,alpha)
    fd = sc[0].deriv(p,.04)
    primary = sc[1].modal_exact(p,fd,r,t)
    ad = sc[1].modal_exact(p,q,r,t)
    common = modal_grid(interpolate(p),interpolate(fd),interpolate(r),interpolate(t),Y241,np.max(abs(r)))
    for name,values in [('native',primary),('ad',ad),('common241',common)]:
        result.update({name+'_'+k:v for k,v in values.items()})
        result[name+'_joint'] = bool(result['spectral'] and values['modal'])
    result['joint'] = result['native_joint']
    for label,sa,sr,so,pr,qo in [('strict',.005,.05,.001,.1,.95),('permissive',.02,.2,.004,.5,.7)]:
        result[label+'_joint'] = bool(np.isfinite(c) and c.imag > 0 and result['cr_abs'] <= sa and result['ci_abs'] <= sa and result['cr_reg'] <= sr and result['ci_reg'] <= sr and result['omega_i_abs'] <= so and primary['mask_n'] >= 32 and primary['p_rel'] <= pr and primary['p_overlap'] >= .9 and primary['q_overlap'] >= qo)
    mask = (abs(Y)<=12+1e-12)&(abs(r)>.02*np.max(abs(r)))
    result['ad_vs_fd4_rel'] = float(np.linalg.norm((q-fd)[mask])/np.linalg.norm(q[mask])) if mask.any() and np.isfinite(q[mask]).all() and np.isfinite(fd[mask]).all() and np.linalg.norm(q[mask]) > 0 else np.nan
    return result
