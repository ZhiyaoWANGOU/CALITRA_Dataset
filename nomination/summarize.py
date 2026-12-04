"""Select operating points separately on source projects and test the declared contrasts."""
import argparse
import csv
import gzip
from itertools import product
from pathlib import Path
import numpy as np
from experiment import HERE, SCORERS, TRANSFORMS, write

MEASURES = ("count","p","r","f1")
STOPS = ("em","fixed","transfer","transfer_k")
JE = "jEdit4.3"


def read(path):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"rt") as f:
        return list(csv.DictReader(f))


def summary(cache,out):
    tables={}
    diagnostics=[]
    for path in sorted(cache.glob("*-grid.csv.gz")):
        for row in read(path):
            key=tuple(row[k] for k in ("project","scorer","transform","pool","rule"))
            value=float(row["value"])
            tables.setdefault(key,{})[value]=np.array([float(row[m]) for m in MEASURES])
        diagnostics.extend(read(path.with_name(path.name.replace("-grid.csv.gz","-diagnostics.csv"))))
    projects=sorted({k[0] for k in tables if k[0]!=JE})
    assert len(projects)==13
    props=sorted({k[1:4] for k in tables})
    assert len(props)==52
    out.mkdir(parents=True,exist_ok=True)
    cells=[]
    curves=[]
    for which in props:
        scorer,transform,pool=which
        meta=dict(scorer=scorer,transform=transform,pool=pool)
        for rule in ("cutoff","topk"):
            grid=sorted(tables[projects[0],*which,rule],reverse=(rule=="cutoff"))
            rows=np.array([[tables[p,*which,rule][v] for v in grid] for p in projects])
            for v,mean in zip(grid,rows.mean(0)):
                curves.append(dict(**meta,rule=rule,value=int(v),**dict(zip(MEASURES,mean))))
            for i,p in enumerate([*projects,JE]):
                train=[j for j in range(13) if j!=i]
                means=rows[train].mean(0)[:,3]
                winner=grid[np.flatnonzero(means.max()-means<=1e-12)[0]]
                def append(name,setting,values):
                    cells.append(dict(project=p,**meta,rule=name,setting=setting,**dict(zip(MEASURES,values))))
                append("transfer" if rule=="cutoff" else "transfer_k",winner,tables[p,*which,rule][winner])
                if rule=="cutoff":
                    append("fixed",60,tables[p,*which,rule][60])
                    for fit in ("em","interior","beta","trunc_f"):
                        (t,m),=tables[p,*which,fit].items()
                        append(fit,t,m)
    write(out/"project-rules.csv.gz",cells)
    write(out/"curves.csv.gz",curves)
    write(out/"diagnostics.csv.gz",diagnostics)
    macro=[]
    index={(r["project"],r["scorer"],r["transform"],r["pool"],r["rule"]):r for r in cells}
    for which in props:
        for rule in (*STOPS,"interior","beta","trunc_f"):
            rs=[index[p,*which,rule] for p in projects]
            macro.append(dict(scorer=which[0],transform=which[1],pool=which[2],rule=rule,
                              **{m:np.mean([r[m] for r in rs]) for m in MEASURES}))
    write(out/"project-means.csv",macro)
    signs=np.array(list(product((-1.,1.),repeat=13)))
    tests=[]
    for scorer,rule,m in product(SCORERS,STOPS,("count","f1")):
        delta=np.array([index[p,scorer,"log","matched",rule][m]-index[p,scorer,"minmax","matched",rule][m] for p in projects])
        obs=delta.mean()
        perm=(signs*delta).mean(1)
        pval=np.mean(np.abs(perm)>=abs(obs)-1e-12)
        tests.append(dict(scorer=scorer,rule=rule,measure=m,delta=obs,
                          wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),
                          losses=int((delta < -1e-12).sum()),p=pval))
    # Direct within-project difference of length contrasts across two rules.
    for scorer in SCORERS:
        diffs = []
        for project in projects:
            def length_gap(rule):
                return (index[project,scorer,"log","matched",rule]["count"]
                        -index[project,scorer,"minmax","matched",rule]["count"])
            diffs.append(length_gap("transfer") - length_gap("em"))
        diffs = np.asarray(diffs)
        obs = diffs.mean()
        pval = np.mean(np.abs((signs*diffs).mean(1)) >= abs(obs)-1e-12)
        tests.append(dict(scorer=scorer,rule="transfer_minus_em",measure="count",delta=obs,
                          wins=int((diffs>1e-12).sum()),ties=int((abs(diffs)<=1e-12).sum()),
                          losses=int((diffs< -1e-12).sum()),p=pval))
    last=0.
    for i,t in enumerate(sorted(tests,key=lambda t:t["p"])):
        last=max(last,min(1.,(len(tests)-i)*t["p"]))
        t["p_holm"]=last
    write(out/"paired.csv",tests)
    archived=read(HERE.parent/"method-comparison/seven-transform-projects.csv")
    diag={(r["project"],r["scorer"],r["transform"],r["pool"]):r for r in diagnostics}
    for r in archived:
        t="log" if r["transformation"]=="rank" else r["transformation"]
        key=(r["project"],"Seven",t,"matched")
        for field,oldfield in (("p","precision"),("r","recall"),("f1","f1"),("count","count_em")):
            np.testing.assert_allclose(index[*key,"em"][field],float(r[oldfield]),atol=1e-10,rtol=0)
        np.testing.assert_allclose([float(diag[key]["map"]),float(diag[key]["gap"]),index[*key,"fixed"]["count"]],
                                   [float(r[k]) for k in ("map","head_gap","count_060")],atol=1e-10,rtol=0)
    hybrids=read(HERE.parent/"method-comparison/hybrid-transform-projects.csv")
    for r in hybrids:
        scorer={"bm25_source_csls":"Source","bm25_enriched_csls":"Enriched"}[r["hybrid"]]
        t="minmax" if r["transform"]=="original" else "log"
        key=(r["project"],scorer,t,"matched")
        for field,oldfield in (("p","precision"),("r","recall"),("f1","f1"),("count","prediction_count")):
            np.testing.assert_allclose(index[*key,"em"][field],float(r[oldfield]),atol=1e-10,rtol=0)
        np.testing.assert_allclose(float(diag[key]["map"]),float(r["map"]),atol=1e-10,rtol=0)
    # Three affine-equivalent forms, under final per-pool scaling, have identical
    # average precision for each single-score ordering across all transforms.
    for p,scorer in product([*projects,JE],("BM25","Jina")):
        aps=[float(diag[p,scorer,t,"matched"]["map"]) for t in TRANSFORMS]
        assert max(aps)-min(aps)<1e-12
    print(len(cells),"project-level rule results,",len(tests),"tests, all 28 method-comparison values matched.")

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("cache",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    summary(args.cache,args.output)
