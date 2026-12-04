"""Checks on the budget, oracle and extended scorer comparisons in fixed-rankings/."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import rankdata
from analyse import PROJECTS, SCORERS, LEVELS, TRANSFORMS, ORDERED, MODELS
from run import equal_lengths
from fixed_rankings import oracle, OUT

def tables(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def linear_program(hits,gold,sizes,budget):
    # One simplex per query, plus one overall expected-depth constraint.
    owner=np.repeat(np.arange(len(gold)),sizes+1)
    depths=np.concatenate([np.arange(n+1) for n in sizes])
    tp=hits[owner,depths]; denom=depths+gold[owner]
    value=np.divide(2.*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom>0)
    constraints=np.vstack([owner==j for j in range(len(gold))]+[depths])
    target=np.r_[np.ones(len(gold)),budget*len(gold)]
    fit=linprog(-value,A_eq=constraints,b_eq=target,bounds=(0,None),method="highs")
    assert fit.success
    return -fit.fun/len(gold)

def validate(inputs):
    z=np.load(OUT.parent/"results/factorial.npz")
    ext=np.load(OUT/"adapter-grids.npz")
    counts=tables("reversal-cells.csv")
    settings=tables("adapter-folds.csv")
    for row in settings:
        p=PROJECTS.index(row["project"])
        a=("TAROT-VSM","FTLR+MC").index(row["adapter"])
        l=LEVELS.index(row["level"]);t=TRANSFORMS.index(row["transform"])
        gr=ext["grid"][:,a,l,t]
        train=gr[[i for i in range(13) if i!=p],:,3].mean(0)
        for h,j,span in [(round(float(row["cutoff"])*100),7,slice(0,101)),(100+int(row["k"]),8,slice(101,151))]:
            assert abs(train[h]-max(train[span]))<=1.01e-12
            np.testing.assert_array_equal(gr[p,h],ext["selected"][p,a,l,t,j])
    for record in tables("fixed-budget.csv"):
        a,b=[MODELS.index(("final",record["scorer"],t)) for t in ("minmax","log")]
        j=(1,3,5,10,20).index(int(record["budget"]))
        delta=z["equal"][:13,a,j,3]-z["equal"][:13,b,j,3]
        assert int(record["win"])+int(record["tie"])+int(record["loss"])==13
        np.testing.assert_allclose(delta.mean(),float(record["delta"]),atol=1e-12)
    for i,p in enumerate(PROJECTS[:13]):
        with np.load(inputs/(p+".npz")) as rec:
            h=rec['head_Seven'].copy(); sizes=rec['size'];mask=np.arange(h.shape[1])<sizes[:,None]
            rectified=h.copy()
            for j,n in enumerate(sizes):
                v=1/np.log2(1+rankdata(-h[j,:n],method='average'))
                rectified[j,:n]=(v-v.min())/np.ptp(v) if np.ptp(v) else 0
            low,high,prob=equal_lengths(rectified,mask,5)
            assert (prob==1 or np.all(low==5)) and (prob==0 or np.all(high==5))
            for s in SCORERS:
                curve=rec['head_'+s]
                ix=MODELS.index(('final',s,'minmax'))
                gap=(curve[:,0]-curve[:,1:5].mean(1)).mean()
                np.testing.assert_allclose(gap,z['diag'][i,ix,1],atol=1e-12)
            ids=np.arange(min(4,len(sizes)))
            vals=oracle(rec['hits_Seven'][ids],rec['gold'][ids],sizes[ids],[1,3,5,10,20])
            ref=[linear_program(rec['hits_Seven'][ids],rec['gold'][ids],sizes[ids],k) for k in (1,3,5,10,20)]
            np.testing.assert_allclose(vals,ref,atol=1e-9)
    for l,level in enumerate(LEVELS):
        for t,transform in enumerate(TRANSFORMS):
            old=[MODELS.index((level,s,transform)) for s in SCORERS]
            a=np.concatenate((z['diag'][:13,old,0],ext['map'][:,:,l,t]),axis=1).mean(0)
            for j,rule in enumerate(ORDERED):
                b=np.concatenate((z['selected'][:13,old,j,3],ext['selected'][:,:,l,t,j,3]),axis=1).mean(0)
                comp=[(a[i]-a[k],b[i]-b[k]) for i,k in combinations(range(7),2)]
                qualified=[(u,v) for u,v in comp if abs(u)>.01 and abs(v)>.01]
                rec=next(r for r in counts if (r['scorers'],r['level'],r['transform'],r['rule'])==('7',level,transform,rule))
                assert len(qualified)==int(rec['eligible'])
                assert sum(u*v<0 for u,v in qualified)==int(rec['reversed'])
    print('Verified all 1,691 CALITRA-7 Top-5 decisions, the five head profiles, 65 independent oracle LPs, and all 180 seven-scorer reversal cells.')
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('inputs',type=Path)
    validate(cli.parse_args().inputs)
