"""A bounded normal/exponential score-distribution control for finite candidate pools."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr


def ranked_cut(head, mask):
    """Fit two truncated densities and maximize estimated within-pool F1 by prefix."""
    interior = head[mask & (head > 0) & (head < 1)]
    n = mask.sum(1)
    if len(interior)<2:
        return np.where(n>1, (mask & (head==1)).sum(1), 0)
    counts, edges = np.histogram(interior, bins=128, range=(0,1))
    def negll(par):
        rate,mu,sd,pi=par
        exp_cdf=np.expm1(-rate*edges)/np.expm1(-rate)
        a=ndtr((edges-mu)/sd)
        gauss_cdf=(a-a[0])/(a[-1]-a[0])
        prob=(1-pi)*np.diff(exp_cdf)+pi*np.diff(gauss_cdf)
        return -counts@np.log(np.maximum(prob,1e-300))/counts.sum()
    fits=[minimize(negll,x,method="L-BFGS-B",
                   bounds=((2.,80.),(.5,1.),(.03,.75),(.01,.99)),
                   options={"maxiter":200,"ftol":1e-12})
          for x in ((4.,.7,.2,.15),(12.,.9,.1,.35))]
    valid=[f for f in fits if f.success and np.isfinite(f.fun)]
    if not valid:
        raise ArithmeticError("Truncated density optimization failed for both starts")
    rate,mu,sd,pi=min(valid,key=lambda f:f.fun).x
    low=rate*np.exp(-rate*head)/(-np.expm1(-rate))
    high=np.exp(-0.5*((head-mu)/sd)**2)/(np.sqrt(2*np.pi)*sd*(ndtr((1-mu)/sd)-ndtr(-mu/sd)))
    p=pi*high/((1-pi)*low+pi*high)
    p=np.where(mask,p,0.)
    p[head==0]=0.
    p[(head==1)&mask]=1.
    depth=np.arange(1,head.shape[1]+1)
    objective=2*np.cumsum(p,axis=1)/(depth+p.sum(1,keepdims=True))
    objective=np.where(mask,objective,-np.inf)
    scores=np.pad(objective,((0,0),(1,0)),constant_values=0)
    # argmax returns the shorter prefix on an exact tie, including empty rows.
    return np.argmax(scores,axis=1)
