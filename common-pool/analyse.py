"""Run the planned two-level analyses from project summaries and paired query records."""
import argparse
import csv
from itertools import combinations, product
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from run import HERE, LEVELS, MODELS, TRANSFORMS, SCORERS, METRICS, RULES, FOCAL, BUDGETS, by_query
from experiment import write

PROJECTS=("albergate","eANCI","eTour","iTrust","smos","Dronology","Derby","Drools","Groovy","Infinispan","Maven","Pig","Seam2","jEdit4.3")
STRATA=("Requirement/class",)*6+("Issue/class",)*7+("Issue/file",)
ORDERED=("fixed","em","interior","beta","distribution","query_em","gap","transfer","transfer_k")
TOL=1e-10
def read(path):
    with path.open() as f: return list(csv.DictReader(f))
def reversals(a,b):
    a,b=np.asarray(a),np.asarray(b)
    pairs=np.triu_indices(len(a),1)
    v=(a[:,None]-a)[pairs]; w=(b[:,None]-b)[pairs]
    eligible=(abs(v)>TOL)&(abs(w)>TOL)
    rev=int(((v*w<0)&eligible).sum()); n=int(eligible.sum())
    return rev,n,len(v)-n,rev/n if n else np.nan
def holm(rows):
    top=0.
    for i,r in enumerate(sorted(rows,key=lambda x:x["p"])):
        top=max(top,min(1.,(len(rows)-i)*r["p"]))
        r["p_holm"]=top
def a12(a,b):
    d=a[:,None]-b
    return float(np.mean((d>TOL)+.5*(abs(d)<=TOL)))
def inference(rq,s,outcome,a,b,margin=0.):
    finite=np.isfinite(a)&np.isfinite(b)
    a,b=a[finite],b[finite]; delta=a-b
    n=len(a);mu=delta.mean();se=delta.std(ddof=1)/np.sqrt(n)
    if margin:
        if se<1e-12: p=float(abs(mu)>=margin)
        else: p=max(stats.t.sf((mu+margin)/se,n-1),stats.t.cdf((mu-margin)/se,n-1))
    else:
        signs=np.asarray(list(product((-1,1),repeat=n)))
        p=np.mean(np.abs((signs*delta).mean(1))>=abs(mu)-1e-12)
    hw=stats.t.ppf(.95,n-1)*se
    return dict(rq=rq,scorer=s,outcome=outcome,margin=margin,n=n,delta=mu,lo90=mu-hw,hi90=mu+hw,
                wins=int((delta>TOL).sum()),ties=int((abs(delta)<=TOL).sum()),a12=a12(a,b),p=p)
def mixed(y):
    size=np.array([len(q) for q in y],float); m=np.array([np.mean(q) for q in y])
    ss=sum(((q-q.mean())**2).sum() for q in y); n=size.sum()
    def fit(ratio):
        weights=size/(1+ratio*size)
        mu=weights@m/weights.sum()
        v=(ss+(weights*(m-mu)**2).sum())/(n-1)
        loss=(n-1)*np.log(max(v,1e-14))+np.log1p(ratio*size).sum()+np.log(weights.sum())
        return loss,mu,v,np.sqrt(v/weights.sum())
    opt=minimize_scalar(lambda x:fit(np.exp(x))[0],bounds=(-24,24),method="bounded")
    ratio=min((0.,np.exp(opt.x)),key=lambda v:fit(v)[0])
    _,mu,v,se=fit(ratio);hw=stats.t.ppf(.975,len(y)-1)*se
    return dict(effect=mu,lo=mu-hw,hi=mu+hw,project_sd=np.sqrt(ratio*v),residual_sd=np.sqrt(v))
def rule_name(i):
    if i<=100:return f"threshold {i/100:.2f}"
    if i<151:return f"Top-{i-100}"
    return RULES[i-151]
def choose(train):
    f=train[...,3]; n=len(MODELS)
    # Restrict ties to the numeric cutoff grid, ordered from high to low.
    threshold=100-np.argmax(f[:,100::-1]>=f[:,:101].max(1)[:,None]-1e-12,axis=1)
    k=101+np.argmax(f[:,101:151]>=f[:,101:151].max(1)[:,None]-1e-12,axis=1)
    fixed=lambda value:np.full(n,value,dtype=int)
    return np.column_stack([fixed(60),fixed(151),fixed(152),fixed(153),fixed(154),fixed(155),fixed(156),threshold,k])
def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    files=[np.load(src/(p+".npz"),allow_pickle=False) for p in PROJECTS]
    grids=np.stack([z["grid"] for z in files]); diags=np.stack([z["diag"] for z in files])
    eq=np.stack([z["equal"] for z in files]); ex=np.stack([z["exchange"] for z in files])
    assert grids.shape==(14,100,158,6) and eq.shape==(14,100,5,6)
    opts=[]; detailed=[]; cost=[]; selected=[]
    for p,name in enumerate(PROJECTS):
        train=grids[[i for i in range(13) if i!=p]].mean(0)
        choices=choose(train); opts.append(choices)
        selected.append(grids[p,np.arange(100)[:,None],choices])
        for c,(lev,s,t) in enumerate(MODELS):
            for r,rule in enumerate(ORDERED):
                detailed.append(dict(project=name,task=STRATA[p],level=lev,scorer=s,transform=t,rule=rule,
                                     setting=rule_name(choices[c,r]),**dict(zip(METRICS,selected[-1][c,r]))))
        for ratio in range(1,21):
            risks=train[:,:,4]+ratio*train[:,:,5]
            ties=np.argwhere(risks<=risks.min()+1e-10)
            # Stable tie rule: lower source mean length, then factor order and setting index.
            short=min(train[c,h,0] for c,h in ties)
            c,h=next((c,h) for c,h in ties if train[c,h,0]<=short+1e-10)
            v=grids[p,c,h]
            cost.append(dict(project=name,task=STRATA[p],ratio=ratio,level=MODELS[c][0],scorer=MODELS[c][1],
                             transform=MODELS[c][2],setting=rule_name(h),ties=len(ties),source_cost=risks[c,h],
                             target_cost=v[4]+ratio*v[5],fp=v[4],fn=v[5],length=v[0],empty_cost=ratio*files[p]["gold"].mean()))
    selected=np.array(selected);opts=np.array(opts);write(out/"stops.csv.gz",detailed);write(out/"cost-folds.csv",cost)
    # Summarize the policy recommended using all 13 source projects (same choice used on jEdit).
    rc=[]
    for r in range(1,21):
        rs=[x for x in cost if x["ratio"]==r]
        policy=rs[-1]
        rc.append(dict(ratio=r,level=policy["level"],scorer=policy["scorer"],transform=policy["transform"],setting=policy["setting"],
                  tied=policy["ties"],cv_cost=np.mean([x["target_cost"] for x in rs[:13]]),cv_length=np.mean([x["length"] for x in rs[:13]]),
                  cv_fp=np.mean([x["fp"] for x in rs[:13]]),cv_fn=np.mean([x["fn"] for x in rs[:13]]),jedit_cost=policy["target_cost"],
                  empty_cost=np.mean([x["empty_cost"] for x in rs[:13]])))
    write(out/"cost-ratios.csv",rc)
    def mod(l,s,t):return MODELS.index((l,s,t))
    def idx(r):return ORDERED.index(r)
    tests=[]; models=[]; query=[]; corr=[]; depths={}
    for s in SCORERS:
        a,b=mod("final",s,"log"),mod("final",s,"minmax")
        for k,m in ((1,"gap"),(2,"decline")):tests.append(inference(1,s,m,diags[:13,a,k],diags[:13,b,k]))
        em=selected[:13,a,idx("em"),0]-selected[:13,b,idx("em"),0]
        transfer=selected[:13,a,idx("transfer"),0]-selected[:13,b,idx("transfer"),0]
        tests.append(inference(2,s,"transfer minus EM",transfer,em))
        ys=[]
        for pid,z in enumerate(files):
            for l in LEVELS:
                for t in FOCAL:
                    c=mod(l,s,t)
                    depths[pid,l,s,t]=z[f"d{c}"][opts[pid,c]]
            if pid<13:
                change=depths[pid,"final",s,"log"]-depths[pid,"final",s,"minmax"]
                ys.append(change[idx("transfer")]-change[idx("em")])
        np.testing.assert_allclose([q.mean() for q in ys],transfer-em,atol=1e-10)
        models.append(dict(scorer=s,queries=sum(map(len,ys)),**mixed(ys)))
        a,b=mod("view",s,"log"),mod("view",s,"minmax")
        tests.append(inference(3,s,"equal F1",eq[:13,a,2,3],eq[:13,b,2,3]))
        for m,v,w in (("equivalent equal F1",eq[:13,a,2,3],eq[:13,b,2,3]),("equivalent MAP",diags[:13,a,0],diags[:13,b,0])):
            tests.append(inference(3,s,m,v,w,.01))
    def rho(a,b):
        return float(stats.spearmanr(a,b).statistic) if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
    for l,s,t,r in product(LEVELS,SCORERS,FOCAL,ORDERED):
        alln=[];allg=[]
        for p,name in enumerate(PROJECTS):
            g=files[p]["gold"]; n=depths[p,l,s,t][idx(r)]; empty=g==0
            corr.append(dict(project=name,level=l,scorer=s,transform=t,rule=r,rho=rho(n,g),empty_queries=int(empty.sum()),
                             proposals_empty=int(n[empty].sum()),abstentions=int((n[empty]==0).sum()),queries=len(n)))
            if p<13: alln.extend(n);allg.extend(g)
        corr.append(dict(project="Pooled13",level=l,scorer=s,transform=t,rule=r,rho=rho(alln,allg),
                         empty_queries=int((np.asarray(allg)==0).sum()),proposals_empty=int(np.asarray(alln)[np.asarray(allg)==0].sum()),
                         abstentions=int(((np.asarray(alln)==0)&(np.asarray(allg)==0)).sum()),queries=len(alln)))
    write(out/"length-reference.csv.gz",corr);write(out/"mixed.csv",models)
    rows=[]; changes=[]; revlookup={}
    for l,t,r in product(LEVELS,TRANSFORMS,ORDERED):
        ids=[mod(l,s,t) for s in SCORERS];ri=idx(r)
        for tag,pids in [("All13",list(range(13))),("Requirement/class",list(range(6))),("Issue/class",list(range(6,13)))]+[(name,[p]) for p,name in enumerate(PROJECTS)]:
            maps=diags[pids][:,ids,0].mean(0); f1=selected[pids][:,ids,ri,3].mean(0)
            rev,den,tie,frac=reversals(maps,f1)
            rows.append(dict(population=tag,level=l,transform=t,rule=r,reversed=rev,eligible=den,tied=tie,rate=frac))
            revlookup[tag,l,t,r]=frac
        m=selected[:13,ids,ri,3].mean(0)
        for alt,other in (("minmax",selected[:13,[mod(l,s,"minmax") for s in SCORERS],ri,3].mean(0)),("em",selected[:13,ids,idx("em"),3].mean(0))):
            rev,den,tie,frac=reversals(other,m)
            changes.append(dict(level=l,transform=t,rule=r,reference=alt,reversed=rev,eligible=den,tied=tie,rate=frac))
    write(out/"reversals.csv.gz",rows);write(out/"one-factor-flips.csv",changes)
    for r in ("fixed","em","transfer","transfer_k"):
        v,w=[np.array([revlookup[p,"final",t,r] for p in PROJECTS[:13]]) for t in ("log","minmax")]
        tests.append(inference(4,"five scorers",r,v,w))
    for group,n in ((1,10),(2,5),(3,15),(4,4)):
        family=[r for r in tests if r["rq"]==group];assert len(family)==n;holm(family)
    write(out/"planned-tests.csv",tests)
    sens=[]
    for margin in (.005,.02):
        rows=[dict(r) for r in tests if r["rq"]==3 and r["margin"]==0]
        for s in SCORERS:
            a,b=mod("view",s,"log"),mod("view",s,"minmax")
            for m,v,w in (("equivalent equal F1",eq[:13,a,2,3],eq[:13,b,2,3]),("equivalent MAP",diags[:13,a,0],diags[:13,b,0])):
                rows.append(inference(3,s,m,v,w,margin))
        holm(rows); sens.extend(r for r in rows if r["margin"]>0)
    write(out/"tost-sensitivity.csv",sens)
    ref=read(HERE.parent/"method-comparison/configuration-means.csv")
    a=np.array([float(q["map"]) for q in ref]);b=np.array([float(q["f1"]) for q in ref]);rev,den,tie,rate=reversals(a,b)
    write(out/"archive.csv",[dict(configurations=len(ref),pairs=len(ref)*(len(ref)-1)//2,reversed=rev,eligible=den,tied=tie,rate=rate,
                                  spearman=stats.spearmanr(a,b).statistic)])
    # Dense arrays retain all project and aggregate numeric inputs for independent reanalysis.
    np.savez_compressed(out/"factorial.npz",projects=PROJECTS,models=MODELS,stops=ORDERED,selected=selected,indices=opts,
                        grids=grids,diag=diags,equal=eq,exchange=ex)
    for f in files:f.close()
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("cache",type=Path);cli.add_argument("out",type=Path)
    args=cli.parse_args();main(args.cache,args.out)
