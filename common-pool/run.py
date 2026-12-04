"""Score the two intervention levels on an identical label-free candidate union."""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nomination"))
from experiment import SCORERS, TRANSFORMS, bounded, transformed
from distribution import ranked_cut

LEVELS = ("final", "view")
MODELS = tuple((l,s,t) for l in LEVELS for s in SCORERS for t in TRANSFORMS)
BUDGETS = (1,3,5,10,20)
RULES = ("em","interior","beta","distribution","query_em","gap","empty")
METRICS = ("length","p","r","f1","fp","fn")
FOCAL = ("minmax","log")
def divide(x,y):
    return np.divide(x,y,out=np.zeros_like(x,dtype=float),where=y!=0)

def by_query(n, hits, gold):
    tp=hits[np.arange(len(gold)),n]
    return np.column_stack((n,divide(tp,n),divide(tp,gold),divide(2*tp,n+gold),n-tp,gold-tp))

def query_em(head, mask):
    """Simultaneous independent fits, freezing each row at its own convergence."""
    size=mask.sum(1)
    x=np.where(mask,head,0.)
    lo,hi=(np.array([np.quantile(row[:n],q) if n else 0. for row,n in zip(x,size)])
           for q in (.3,.9))
    var=np.maximum(divide((x*x).sum(1),size)-divide(x.sum(1),size)**2,1e-6)
    pi=np.full(len(size),.15)
    active=(size>=2)&(np.ptp(head,axis=1)>1e-12)&(head[:,0]>0)
    usable=active.copy()
    for _ in range(100):
        if not active.any(): break
        ix=np.flatnonzero(active); data=x[ix]; valid=mask[ix]
        a,b,v,m=(z[ix,None] for z in (lo,hi,var,pi))
        w=expit((2*data*(b-a)+a*a-b*b)/(2*v)+np.log(m/(1-m)))
        wl=(1-w)*valid; wh=w*valid
        u=(wl*data).sum(1)/np.maximum(wl.sum(1),1e-10)
        h=(wh*data).sum(1)/np.maximum(wh.sum(1),1e-10)
        v2=np.maximum((wl*(data-u[:,None])**2+wh*(data-h[:,None])**2).sum(1)/size[ix],1e-6)
        m2=np.clip(wh.sum(1)/size[ix],1e-4,1-1e-4)
        diff=np.maximum.reduce([abs(old[ix]-new) for old,new in zip((lo,hi,var,pi),(u,h,v2,m2))])
        lo[ix],hi[ix],var[ix],pi[ix]=u,h,v2,m2
        active[ix]=diff>=1e-7
    odds=(2*x*(hi-lo)[:,None]+(lo**2-hi**2)[:,None])/(2*var[:,None])+np.log(pi/(1-pi))[:,None]
    return ((odds>=0)&mask).sum(1)*usable

def equal_lengths(head,mask,budget):
    """Mixture of strict and inclusive thresholds with exactly the target expected total."""
    values=head[mask]
    target=budget*len(head)
    assert len(values)>=target
    cut=np.partition(values,len(values)-target)[len(values)-target]
    lo=((head>cut)&mask).sum(1)
    hi=((head>=cut)&mask).sum(1)
    prob=(target-lo.sum())/(hi.sum()-lo.sum())
    assert 0<=prob<=1 and abs((lo+(hi-lo)*prob).mean()-budget)<1e-10
    return lo,hi,prob

def panels(core,head,mask,hits,gold,full_hits):
    size=mask.sum(1); valid=head[:,0]>0
    values=head[mask]
    def em_cut(v):
        l,h,var,pi=core.frozen.fit(v)
        return (l+h)/2+var*np.log((1-pi)/pi)/(h-l) if h>l else np.inf
    nrange=range(101)
    cutoffs=[((head>=k/100)&mask).sum(1) for k in nrange]
    tops=[np.full(len(size),min(k,full_hits.shape[1])) for k in range(1,51)]
    gaps=np.where(mask[:,1:],head[:,:-1]-head[:,1:],-np.inf)
    gap=1+np.argmax(gaps,axis=1)
    extra=[((head>=c)&mask).sum(1)*valid for c in (em_cut(values),em_cut(values[(values>0)&(values<1)]),bounded(values))]
    extra.extend((ranked_cut(head,mask),query_em(head,mask),np.where(valid,gap,0),np.zeros_like(size)))
    depth=np.asarray(cutoffs+tops+extra,dtype=np.int16)
    grid=np.asarray([by_query(n,hits,gold).mean(0) for n in depth])
    assert (np.diff(depth[:101],axis=0)<=0).all()
    fullcum=full_hits.cumsum(axis=1)
    true=gold>0
    effort=[(1+np.argmax(fullcum[true]>=np.ceil(gold[true]*k/10)[:,None],axis=1)).mean() for k in range(1,11)]
    ap=divide((full_hits*fullcum/(1+np.arange(full_hits.shape[1]))).sum(1),gold).mean()
    head10=head[:,:10]
    slopes=-(head10 @ (np.arange(10)-4.5))/82.5
    diag=np.r_[ap,(head[:,0]-head[:,1:5].mean(1)).mean(),slopes.mean(),head10.mean(0),effort,
               divide(hits[np.arange(len(size)),size][true],gold[true]).mean(),size.mean()]
    matched=[equal_lengths(head,mask,k) for k in BUDGETS]
    eq=np.asarray([by_query(lo,hits,gold).mean(0)*(1-a)+by_query(hi,hits,gold).mean(0)*a for lo,hi,a in matched])
    return grid,diag,eq,depth,matched

def prepare(meta,general,core,snapshot,lookup_gold):
    project,old,new,embedding,_=snapshot(meta,general)
    codes,links=lookup_gold(meta); index={c:i for i,c in enumerate(codes)}
    gold=np.array([len(x) for x in links]); truth=np.zeros((len(gold),len(codes)),bool)
    for i,ls in enumerate(links): truth[i,[index[c] for c in ls]]=True
    raw={k:np.asarray(v,float) for k,v in {"bm25_source":old["bm25_source"],"bm25":old["bm25"],**{k:new[k] for k in core.EXTRA},"cosine":embedding}.items()}
    del old,new
    ranks={k:rankdata(-x,axis=1,method="average") for k,x in raw.items()}
    csls=2*raw["cosine"]-core.topmean(raw["cosine"],10,1)-core.topmean(raw["cosine"],10,0)
    pool=core.topmask(csls)|core.topmask(raw["cosine"])|core.topmask(raw["bm25_source"])|core.topmask(raw["bm25"])
    grouped={}
    for t in TRANSFORMS:
        views={k:transformed(raw[k],ranks[k],t,core) for k in set(core.NAMING+core.FUNCTION)}
        grouped[t]=(np.mean([views[k] for k in core.FUNCTION],axis=0)+np.mean([views[k] for k in core.NAMING],axis=0))/2
        pool|=core.topmask(grouped[t])
    sizes=pool.sum(1); assert sizes.min()>=20
    mask=np.arange(sizes.max())<sizes[:,None]
    def representation(s,t):
        if s=="Seven": lex=grouped[t]
        else:
            name={"BM25":"bm25_source","Jina":"cosine","Source":"bm25_source","Enriched":"bm25"}[s]
            lex=transformed(raw[name],ranks[name],t,core)
        if s in ("BM25","Jina"):
            name="cosine" if s=="Jina" else "bm25_source"
            # Preserve exact original tie groups and enforce pool-first ordering.
            order=np.argsort(-(core.normalize(raw[name])+2*pool),axis=1,kind="stable")
            src=np.take_along_axis(lex,order[:,:mask.shape[1]],1)
            head=np.zeros(mask.shape)
            for i,n in enumerate(sizes): head[i,:n]=core.normalize(src[i:i+1,:n])[0]
        else:
            score,evidence=core.fuse(lex,csls,pool)
            order=np.argsort(-score,axis=1,kind="stable")
            head=np.where(mask,np.take_along_axis(evidence,order[:,:mask.shape[1]],1),0.)
        assert np.array_equal(np.take_along_axis(pool,order[:,:mask.shape[1]],1),mask)
        return order,head
    return project, gold, truth, pool, sizes, mask, representation

def execute(meta,general,core,snapshot,lookup_gold,destination):
    project,gold,truth,pool,sizes,mask,representation=prepare(meta,general,core,snapshot,lookup_gold)
    base={s:representation(s,"minmax") for s in SCORERS}
    gridrows=[];diagnostics=[];equal=[];extras={"gold":gold}; matches={}
    for idx,(level,s,t) in enumerate(MODELS):
        if level=="final":
            order,reference=base[s]; head=np.zeros_like(reference)
            for i,n in enumerate(sizes):
                x=reference[i:i+1,:n];r=rankdata(-x,axis=1,method="average")
                head[i,:n]=core.normalize(transformed(x,r,t,core))[0]
        else:
            order,head=representation(s,t)
        assert np.all(np.diff(head,axis=1)[mask[:,1:]]<=1e-10)
        fullhits=np.take_along_axis(truth,order,1)
        hits=np.pad(fullhits[:,:mask.shape[1]].cumsum(1),((0,0),(1,0)))
        gr,diag,eq,depth,match=panels(core,head,mask,hits,gold,fullhits)
        gridrows.append(gr);diagnostics.append(diag);equal.append(eq)
        if t in FOCAL:
            extras[f"d{idx}"]=depth; extras[f"h{idx}"]=hits.astype(np.int16)
            matches[level,s,t]=(match,hits)
    gridrows=np.array(gridrows); diagnostics=np.array(diagnostics)
    for s in SCORERS:
        ids=[MODELS.index(("final",s,t)) for t in TRANSFORMS]
        np.testing.assert_array_equal(diagnostics[ids,0],np.full(len(ids),diagnostics[ids[0],0]))
        np.testing.assert_array_equal(gridrows[ids,101:151],np.repeat(gridrows[ids[0]:ids[0]+1,101:151],len(ids),axis=0))
    exchange=[]
    for level in LEVELS:
        for s in SCORERS:
            for t in FOCAL:
                m,_=matches[level,s,t]
                for rt in FOCAL:
                    _,h=matches[level,s,rt]
                    exchange.append([by_query(lo,h,gold).mean(0)*(1-a)+by_query(hi,h,gold).mean(0)*a for lo,hi,a in m])
    np.savez_compressed(destination/(project+".npz"),grid=gridrows,diag=diagnostics,equal=np.array(equal),
                        exchange=np.array(exchange),**extras)
    print(project,truth.shape,"pool",sizes.min(),sizes.max(),flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("implementation",type=Path,help="directory of the CALITRA implementation (module quality) with its feature files");cli.add_argument("destination",type=Path)
    cli.add_argument("--project");args=cli.parse_args()
    sys.path.insert(0,str(args.implementation.resolve()))
    from quality import core,snapshot,lookup_gold
    metas=core.metas()
    with np.load(core.paths(metas[0]["alias"])["old"]) as data: general=data.files
    args.destination.mkdir(exist_ok=True,parents=True)
    for meta in [*metas,None]:
        if args.project and args.project!=(meta["project"] if meta else "jEdit4.3"): continue
        execute(meta,general,core,snapshot,lookup_gold,args.destination)
