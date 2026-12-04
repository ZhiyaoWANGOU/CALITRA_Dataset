"""Exploratory analyses on the fixed common-pool rankings, beyond the four planned test families. Project-equal unless identified."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy import stats, integrate, optimize
from analyse import HERE, PROJECTS, SCORERS, TRANSFORMS, LEVELS, MODELS, BUDGETS, ORDERED, holm, inference
from run import equal_lengths, divide, by_query

OUT=HERE/"fixed-rankings"
def write(name, rows):
    with (OUT/name).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader();writer.writerows(rows)

def oracle(hits, gold, sizes, budgets):
    # Upper concave envelope per query permits randomized prefix depth.
    # A unit of expected budget goes to the largest remaining marginal gain.
    segments=[]
    for h,g,n in zip(hits,gold,sizes):
        k=np.arange(n+1)
        score=divide(2.*h[:n+1],k+g)
        hull=[]
        for j in k:
            while len(hull)>=2:
                a,b=hull[-2:]
                if (score[b]-score[a])*(j-b)>(score[j]-score[b])*(b-a):break
                hull.pop()
            hull.append(j)
        for a,b in zip(hull,hull[1:]):
            segments.append(((score[b]-score[a])/(b-a), b-a))
    segments.sort(reverse=True)
    slopes,widths=np.array(segments).T
    edges=np.r_[0,np.cumsum(widths)]
    vals=np.r_[0,np.cumsum(widths*slopes)]
    return np.interp(np.array(budgets)*len(gold),edges,vals)/len(gold)

def detectable(n, alpha):
    df=n-1
    cut=stats.t.ppf(1-alpha/2,df)
    def power(d):
        shift=d*np.sqrt(n)
        return stats.nct.sf(cut,df,shift)+stats.nct.cdf(-cut,df,shift)
    difference=optimize.brentq(lambda d:power(d)-.8,.01,4)
    # Probability the ordinary TOST CI falls inside +/-margin if true mean difference is 0.
    t=stats.t.ppf(1-alpha,df)
    def eqpower(m):
        upper=n*df*m*m/t**2
        def term(v):
            lim=m*np.sqrt(n)-t*np.sqrt(v/df)
            return max(2*stats.norm.cdf(lim)-1,0)*stats.chi2.pdf(v,df)
        return integrate.quad(term,0,upper)[0]
    margin=optimize.brentq(lambda m:eqpower(m)-.8,.01,3)
    return difference,margin

def main(src):
    z=np.load(HERE/"results/factorial.npz")
    ngrids=z["grids"][:13]
    selected=z["selected"][:13]
    ids=PROJECTS[:13]
    extras=[np.load(src/(p+".npz")) for p in ids]
    effect=[]; curves=[]; shapes=[]; buckets=[]; powers=[]
    for s in SCORERS:
        a,b=[MODELS.index(("final",s,t)) for t in ("minmax","log")]
        for j,k in enumerate(BUDGETS):
            x,y=z["equal"][:13,a,j,3],z["equal"][:13,b,j,3]
            row=inference(3,s,"minmax minus log",x,y); d=x-y
            hw=stats.t.ppf(.975,12)*stats.sem(d)
            effect.append(dict(scorer=s,budget=k,minmax=x.mean(),log=y.mean(),uniform=ngrids[:,a,100+k,3].mean(),
                delta=d.mean(),lo=d.mean()-hw,hi=d.mean()+hw,win=row["wins"],tie=row["ties"],
                loss=13-row["wins"]-row["ties"],p=row["p"]))
        for i,(p,q) in enumerate(zip(ids,extras)):
            h=q["head_"+s]; hits=q["hits_"+s]; gold=q["gold"]; size=q["size"]; mask=np.arange(h.shape[1])<size[:,None]
            gap=h[:,0]-h[:,1:5].mean(1); slope=-(h[:,:10]@(np.arange(10)-4.5))/82.5
            for feature,vals in [("gap",gap),("decline",slope)]:
                q10,q25,med,q75,q90=np.quantile(vals,[.1,.25,.5,.75,.9])
                shapes.append(dict(project=p,scorer=s,feature=feature,p10=q10,q25=q25,median=med,q75=q75,p90=q90,iqr=q75-q25))
            lo,hi,prob=equal_lengths(h,mask,5)
            x=(1-prob)*by_query(lo,hits,gold)+prob*by_query(hi,hits,gold)
            np.testing.assert_allclose(x.mean(0),z["equal"][i,a,2],atol=1e-12)
            if s!="Seven": continue
            baseline=by_query(np.full(len(gold),5),hits,gold)
            d=x[:,0]; bins=np.select([d<5-1e-10,abs(d-5)<=1e-10,d<=10],['<5','=5','(5,10]'],default='>10')
            for tag in ('<5','=5','(5,10]','>10'):
                pick=bins==tag
                if not pick.any():continue
                for cond,v in [('minmax',x),('uniform',baseline)]:
                    buckets.append(dict(project=p,bin=tag,policy=cond,n=pick.sum(),depth=v[pick,0].sum(),hits=(v[pick,0]-v[pick,4]).sum(),
                      precision=v[pick,1].sum(),f1=v[pick,3].sum(),gold=gold[pick].sum(),gap=gap[pick].sum()))
            upper=oracle(hits,gold,size,BUDGETS)
            for j,k in enumerate(BUDGETS):
                u=ngrids[i,a,100+k,3]; m,l=z["equal"][i,[a,b],j,3]
                assert upper[j]>=max(m,l,u)-1e-10
                curves.append(dict(project=p,budget=k,oracle=upper[j],uniform=u,minmax=m,log=l))
    holm(effect)
    write("fixed-budget.csv",effect);write("oracle.csv",curves);write("shape.csv",shapes);write("bins.csv",buckets)
    # Standardized normal paired-design sensitivity; Holm first-step threshold is conservative.
    for alpha in (.05,.05/15):
        d,m=detectable(13,alpha)
        for s in SCORERS:
            a,b=[MODELS.index(("view",s,t)) for t in ("minmax","log")]
            contrasts={"matched F1":z["equal"][:13,a,2,3]-z["equal"][:13,b,2,3],
                       "MAP":z["diag"][:13,a,0]-z["diag"][:13,b,0]}
            for metric,delta in contrasts.items():
                sd=delta.std(ddof=1)
                if sd==0: continue  # The two single-input MAP comparisons are exact identities.
                powers.append(dict(alpha=alpha,scorer=s,metric=metric,sd=sd,difference80=d*sd,margin80=m*sd,d_standard=d,m_standard=m))
    write("design-sensitivity.csv",powers)
    # Comparator has the same ranking choices and source-fold loss; only its stops are restricted.
    cost=[]
    for p,project in enumerate(ids):
        train=np.delete(ngrids,p,axis=0).mean(0)
        available=np.r_[157,101:151]
        for ratio in range(1,21):
            risks=train[...,4]+ratio*train[...,5]; tab=risks[:,available]; ties=np.argwhere(tab<=tab.min()+1e-10)
            c,j=min(ties,key=lambda ij:(round(train[ij[0],available[ij[1]],0],10),ij[0],ij[1]))
            h=available[j];v=ngrids[p,c,h]
            canonical=MODELS.index(("final","Seven","minmax"))
            scalar_loss=risks[canonical,available]
            index=np.flatnonzero(scalar_loss<=scalar_loss.min()+1e-10)[0]
            simple=ngrids[p,canonical,available[index]]
            cost.append(dict(project=project,ratio=ratio,canonical_cost=simple[4]+ratio*simple[5],
                             canonical_k=int(index),model='|'.join(MODELS[c]),k=h-100 if h!=157 else 0,cost=v[4]+ratio*v[5],length=v[0]))
    write("topk-cost.csv",cost)
    # Seven-scorer comparison keeps every original pool and operating point. Adapter inputs are scores, not native link decisions.
    adapters=np.stack([f["adapter_grid"] for f in extras]); mapextra=np.stack([f["adapter_map"] for f in extras])
    extended=np.empty((13,2,2,10,9,6)); settings=[]
    for p in range(13):
        train=np.delete(adapters,p,axis=0).mean(0)
        for a,l,t in np.ndindex(2,2,10):
            scores=train[a,l,t,:,3]
            thr=100-np.argmax(scores[100::-1]>=scores[:101].max()-1e-12)
            k=101+np.argmax(scores[101:151]>=scores[101:151].max()-1e-12)
            ix=[60,151,152,153,154,155,156,thr,k]
            extended[p,a,l,t]=adapters[p,a,l,t,ix]
            settings.append(dict(project=ids[p],adapter=("TAROT-VSM","FTLR+MC")[a],level=LEVELS[l],transform=TRANSFORMS[t],cutoff=thr/100,k=k-100))
    write("adapter-folds.csv",settings)
    np.savez_compressed(OUT/"adapter-grids.npz",grid=adapters,map=mapextra,selected=extended,projects=ids)
    allnames=(*SCORERS,"TAROT-VSM","FTLR+MC")
    pairs=[];cells=[]
    for l,level in enumerate(LEVELS):
        for t,transform in enumerate(TRANSFORMS):
            old=[MODELS.index((level,s,transform)) for s in SCORERS]
            maps=np.r_[z["diag"][:13,old,0].mean(0),mapextra[:,:,l,t].mean(0)]
            for j,rule in enumerate(ORDERED):
                fs=np.r_[selected[:,old,j,3].mean(0),extended[:,:,l,t,j,3].mean(0)]
                for m in (5,7):
                    eligible=rev=0
                    for u,v in combinations(range(m),2):
                        dm=maps[u]-maps[v];df=fs[u]-fs[v]
                        ok=min(abs(dm),abs(df))>.010
                        opp=dm*df<0
                        eligible+=ok;rev+=ok and opp
                        if m==7:
                            pairs.append(dict(level=level,transform=transform,rule=rule,first=allnames[u],second=allnames[v],map_gap=dm,f1_gap=df,eligible=int(ok),reversal=int(ok and opp)))
                    cells.append(dict(scorers=m,level=level,transform=transform,rule=rule,eligible=eligible,reversed=rev,
                      rankfit=int(transform in ("log","rr1","rr10","rr60","borda") and rule=="distribution")))
    write("reversal-pairs.csv",pairs); write("reversal-cells.csv",cells)
    for f in extras:f.close()
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("inputs",type=Path)
    main(cli.parse_args().inputs)
