"""Accounting checks for the query, project and fold records."""
import argparse
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import csv
import gzip
import io
import numpy as np
from analyse import HERE, PROJECTS, MODELS, ORDERED, FOCAL, LEVELS, SCORERS, TRANSFORMS, BUDGETS, read

def check(result):
    with np.load(result/'factorial.npz',allow_pickle=False) as f:
        selected,grids,diag,equal,exchange,indices=[f[k] for k in ('selected','grids','diag','equal','exchange','indices')]
        assert list(f['projects'])==list(PROJECTS)
        assert list(map(tuple,f['models']))==list(MODELS)
    assert np.isfinite(grids).all() and np.isfinite(diag).all()
    np.testing.assert_allclose(equal[...,0],np.broadcast_to(BUDGETS,equal[...,0].shape),atol=1e-12)
    np.testing.assert_allclose(exchange[...,0],np.broadcast_to(BUDGETS,exchange[...,0].shape),atol=1e-12)
    for s in SCORERS:
        ids=[MODELS.index(('final',s,t)) for t in TRANSFORMS]
        np.testing.assert_array_equal(diag[:,ids,0],np.broadcast_to(diag[:,ids[0]:ids[0]+1,0],diag[:,ids,0].shape))
        a=grids[:,ids,101:151]; np.testing.assert_array_equal(a,np.broadcast_to(a[:,:1],a.shape))
    with ZipFile(result/'project-inputs.zip') as archive:
        for p,name in enumerate(PROJECTS):
            with np.load(io.BytesIO(archive.read(name+'.npz')),allow_pickle=False) as f:
                gold=f['gold'];q=len(gold); rr=np.arange(q)
                for c,(l,s,t) in enumerate(MODELS):
                    if t not in FOCAL:continue
                    depth=f[f'd{c}']; cum=f[f'h{c}']; hits=cum[rr[None,:],depth]
                    denom=depth+gold
                    qf=np.divide(2.*hits,denom,out=np.zeros_like(hits,dtype=float),where=denom>0)
                    np.testing.assert_allclose(qf.mean(1),grids[p,c,:,3],atol=1e-12)
                    np.testing.assert_allclose((depth-hits).mean(1),grids[p,c,:,4],atol=1e-12)
                    np.testing.assert_allclose((gold-hits).mean(1),grids[p,c,:,5],atol=1e-12)
            training=np.stack([grids[j] for j in range(13) if j!=p]).mean(0)
            for c in range(len(MODELS)):
                for r,sl in ((7,slice(0,101)),(8,slice(101,151))):
                    cut=indices[p,c,r]
                    assert cut in range(sl.start,sl.stop)
                    assert abs(training[c,cut,3]-max(training[c,sl,3]))<=1.01e-12
                np.testing.assert_array_equal(selected[p,c],grids[p,c,indices[p,c]])
    with gzip.open(result/'reversals.csv.gz','rt') as f:
        for rec in csv.DictReader(f):
            if rec['population']!='All13':continue
            ids=[MODELS.index((rec['level'],s,rec['transform'])) for s in SCORERS]
            mp=diag[:13,ids,0].mean(0); f1=selected[:13,ids,ORDERED.index(rec['rule']),3].mean(0)
            comp=[(mp[a]-mp[b],f1[a]-f1[b]) for a,b in combinations(range(5),2)]
            eligible=[(a,b) for a,b in comp if min(abs(a),abs(b))>1e-10]
            assert (sum(a*b<0 for a,b in eligible),len(eligible),10-len(eligible))==tuple(int(rec[k]) for k in ('reversed','eligible','tied'))
    for row in read(result/'cost-folds.csv'):
        np.testing.assert_allclose(float(row['fp'])+int(row['ratio'])*float(row['fn']),float(row['target_cost']))
    print('Verified all project budgets, fixed orders and rank budgets, focal per-query F1/FP/FN, fold settings, aggregate reversals and cost identities.')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('result',nargs='?',type=Path,default=HERE/'results')
    check(cli.parse_args().result)
