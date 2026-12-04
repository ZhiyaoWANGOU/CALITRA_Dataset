"""Cross score representations and stopping rules on frozen traceability inputs."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from distribution import ranked_cut

HERE = Path(__file__).resolve().parent
TRANSFORMS = ("minmax", "log", "rr1", "rr10", "rr60", "borda", "raw", "z", "l1", "logistic")
SCORERS = ("BM25", "Jina", "Source", "Enriched", "Seven")


def transformed(x, ranks, method, core):
    if method == "raw":
        return x
    if method == "minmax":
        return core.normalize(x)
    if method == "l1":
        scale = np.abs(x).sum(1, keepdims=True)
        return np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
    if method in ("z", "logistic"):
        sd = x.std(1, keepdims=True)
        z = np.divide(x-x.mean(1, keepdims=True), sd, out=np.zeros_like(x), where=sd > 0)
        return z if method == "z" else expit(z)
    if method == "log":
        y = 1/np.log2(1+ranks)
    elif method == "borda":
        y = (x.shape[1]-ranks)/max(x.shape[1]-1, 1)
    else:
        y = 1/(int(method[2:])+ranks)
    y[np.ptp(x, axis=1) == 0] = 0
    return y


def bounded(values):
    """Conditional interior mixture of decreasing Beta(1,b) and increasing Beta(a,1)."""
    x = values[(values > 0) & (values < 1)]
    if not len(x):
        return 0.5
    lx, ly = np.log(x), np.log1p(-x)
    a, b, pi = 2., 2., .15
    for _ in range(100):
        def odds(u, v):
            return np.log(pi/(1-pi)) + np.log(a/b) + (a-1)*u - (b-1)*v
        w = expit(odds(lx, ly))
        # Shape parameters constrained to [1,10000] preserve monotone posterior odds.
        new = (np.clip(w.sum()/max(-w@lx, 1e-12), 1., 10000.),
               np.clip((1-w).sum()/max(-(1-w)@ly, 1e-12), 1., 10000.),
               np.clip(w.mean(), .0001, .9999))
        delta = max(abs(t-s) for t,s in zip(new,(a,b,pi)))
        a,b,pi = new
        if delta < 1e-7:
            break
    lo,hi = 0.,1.
    for _ in range(50):
        mid = (lo+hi)/2
        if odds(np.log(mid), np.log1p(-mid)) >= 0:
            hi = mid
        else:
            lo = mid
    return hi


def measure(core, lexical, semantic, pool, truth, key, saved_order=None):
    if semantic is None:
        # A strictly monotone transformation preserves the sole input ordering.
        # Use the canonical raw order, including its tie rule, for the pool and tail.
        order = saved_order
        e = np.zeros_like(lexical)
        for i, mask in enumerate(pool):
            if mask.any():
                e[i, mask] = core.normalize(lexical[i, mask][None])[0]
    else:
        scores, e = core.fuse(lexical, semantic, pool)
        order = np.argsort(-scores, axis=1, kind="stable")
    nh = pool.sum(1)
    width = max(int(nh.max()), min(50, order.shape[1]))
    pos = np.arange(width)
    mask = pos < nh[:, None]
    indices = order[:, :width]
    # A single scorer may have a constant row, which nominates nothing.
    np.testing.assert_array_equal(np.take_along_axis(pool, indices, 1), mask)
    head = np.take_along_axis(e, indices, 1)
    assert np.all(np.diff(head, axis=1)[mask[:,1:]] <= 1e-10)
    values = head[mask]
    full_hits = np.take_along_axis(truth, order, 1)
    gold_n = truth.sum(1)
    hits = np.pad(full_hits[:, :width].cumsum(1), ((0,0),(1,0)))
    def ratio(v,d):
        return np.divide(v,d,out=np.zeros(len(d)),where=d>0)
    ap = ratio((full_hits * (full_hits.cumsum(1)/(np.arange(order.shape[1])+1))).sum(1),gold_n).mean()
    idx = np.arange(len(nh))
    nonconstant = (head.max(1)-np.min(np.where(mask,head,np.inf),axis=1)) >= 1e-12
    def parameters(data):
        if len(data)<2 or np.ptp(data)<1e-12:
            return (0.,0.,1.,.5)
        return core.frozen.fit(data)
    def boundary(pars):
        low,high,var,pi = pars
        return (low+high)/2 + var*np.log((1-pi)/pi)/(high-low) if high>low else np.inf
    def row(rule, setting, count):
        tp = hits[idx,count]
        return dict(**key, rule=rule,value=setting, count=count.mean(),
                    p=ratio(tp,count).mean(),r=ratio(tp,gold_n).mean(),f1=ratio(2*tp,count+gold_n).mean())
    fixed = []
    for k in range(101):
        n = ((head>=k/100)&mask).sum(1)
        fixed.append(row("cutoff",k,n))
    for k in range(1,51):
        fixed.append(row("topk",k,np.full(len(nh), min(k,order.shape[1]))))
    specials = []
    full_fit = parameters(values)
    for rule,t in (("em",boundary(full_fit)), ("interior",boundary(parameters(values[(values>0)&(values<1)]))),
                   ("beta",bounded(values))):
        selected = ((head>=t)&mask).sum(1)*nonconstant
        specials.append(row(rule, float(t), selected))
    specials.append(row("trunc_f", -1, ranked_cut(head,mask)))
    eligible = nh >= 5
    pool_recall = ratio(hits[idx,nh], gold_n)
    detail = dict(**key, map=ap,gap=(head[eligible,0]-head[eligible,1:5].mean(1)).mean(),
                  gap_queries=int(sum(eligible)), queries=len(nh), linked=int((gold_n>0).sum()),
                  pool_recall=pool_recall.mean(), linked_pool_recall=pool_recall[gold_n>0].mean(),
                  mean_pool=nh.mean(), endpoint_fraction=float(np.mean((values==0)|(values==1))))
    lo,hi,var,pi = full_fit
    def log_normal(mean, variance):
        return -0.5*(np.log(2*np.pi*variance)+(values-mean)**2/variance)
    ll_one = log_normal(values.mean(), max(float(values.var()),1e-6)).sum()
    ll_two = np.logaddexp(np.log1p(-pi)+log_normal(lo,var), np.log(pi)+log_normal(hi,var)).sum()
    # BIC1 - BIC2, with two free parameters for one Gaussian and four for the mixture.
    detail["bic_one_minus_two"] = 2*(ll_two-ll_one) - 2*np.log(len(values))
    for k in (5,10,20):
        n = np.full(len(nh),min(k,order.shape[1]))
        detail[f"r{k}"] = ratio(hits[idx,n],gold_n).mean()
    return fixed+specials,detail


def project(meta, general, core, snapshot, lookup_gold):
    project, old, new, raw, archive = snapshot(meta,general)
    codes,gold = lookup_gold(meta)
    index = {name:i for i,name in enumerate(codes)}
    truth = np.zeros((len(gold),len(codes)),bool)
    for i,links in enumerate(gold):
        truth[i,[index[n] for n in links]] = True
    x = {k:np.asarray(v,dtype=float) for k,v in {"bm25_source":old["bm25_source"],
         "bm25":old["bm25"], **{k:new[k] for k in core.EXTRA}, "cosine":raw}.items()}
    ranks = {k:rankdata(-a,method="average",axis=1) for k,a in x.items()}
    csls = 2*x["cosine"]-core.topmean(x["cosine"],10,1)-core.topmean(x["cosine"],10,0)
    smask = core.topmask(csls)
    def grouped(v):
        return (np.mean([v[k] for k in core.FUNCTION],axis=0)+np.mean([v[k] for k in core.NAMING],axis=0))/2
    def seven_pool(m):
        bank={k:transformed(a,ranks[k],m,core) for k,a in x.items() if k not in ("bm25","cosine")}
        return core.topmask(grouped(bank)) | smask
    masks = {"BM25":core.topmask(x["bm25_source"]), "Jina":core.topmask(x["cosine"]),
             "Source":core.topmask(x["bm25_source"])|smask,"Enriched":core.topmask(x["bm25"])|smask,
             "Seven":seven_pool("log")}
    minpool = seven_pool("minmax")
    single_order = {s:np.argsort(-x[k],axis=1,kind="stable") for s,k in (("BM25","bm25_source"),("Jina","cosine"))}
    grid, details = [],[]
    for how in TRANSFORMS:
        v = {k:transformed(a,ranks[k],how,core) for k,a in x.items()}
        seven = grouped(v)
        for scorer,lexical in zip(SCORERS,(v["bm25_source"],v["cosine"],v["bm25_source"],v["bm25"],seven)):
            sem = None if scorer in single_order else csls
            pools = [("matched",masks[scorer])]
            if scorer=="Seven" and how in ("log","minmax"):
                pools.append(("minmax_pool",minpool))
            for label,mask in pools:
                keys=dict(project=project,scorer=scorer,transform=how,pool=label)
                rows, detail = measure(core,lexical,sem,mask,truth,keys,single_order.get(scorer))
                grid.extend(rows)
                details.append(detail)
    return grid,details


def write(path, rows):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"wt",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("implementation",type=Path,help="directory of the CALITRA implementation (module quality) with its feature files")
    p.add_argument("output",type=Path)
    p.add_argument("--project")
    a=p.parse_args()
    sys.path.insert(0,str(a.implementation.resolve()))
    from quality import core,snapshot,lookup_gold
    metas=core.metas()
    with np.load(core.paths(metas[0]["alias"])["old"]) as old:
        general=old.files
    a.output.mkdir(exist_ok=True,parents=True)
    for meta in [*metas,None]:
        name=meta["project"] if meta else "jEdit4.3"
        if a.project and name!=a.project:
            continue
        grid,diag=project(meta,general,core,snapshot,lookup_gold)
        write(a.output/(name+"-grid.csv.gz"),grid)
        write(a.output/(name+"-diagnostics.csv"),diag)
        print("Completed", name,len(grid),flush=True)
if __name__=="__main__":
    main()
