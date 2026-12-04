"""Score completed cached judgments, keeping projects as the independent units."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from run_llm import HERE, IDS, MODEL, ROBUST, file_hash, finished, history, load_inputs, parse, read_rows

REQ = {"albergate","eANCI","eTour","iTrust","smos","Dronology"}
DEV = {"albergate","eANCI"}
METRICS = ("precision","recall","f1","mean_length","median_length")
GRID = np.arange(21)/20


def emit(folder, name, fields, rows):
    path = folder/(name+".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as stream:
        w = csv.DictWriter(stream,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def scores(ng, hits, lengths):
    return dict(precision=float(np.mean(hits/np.maximum(1,lengths))),
                recall=float(np.mean(hits/np.maximum(1,ng))),
                f1=float(np.mean(2*hits/np.maximum(1,ng+lengths))),
                mean_length=float(np.mean(lengths)),median_length=float(np.median(lengths)))


def memo(row, reply):
    correct = set(row["correct"])
    native = row["native"]
    rank = []
    probs = []
    selected = []
    if reply is not None:
        lookup = {x["id"]:x for x in reply["candidates"]}
        rank = sorted(IDS,key=lambda c:-lookup[c]["probability"])
        probs = [lookup[c]["probability"] for c in rank]
        selected = [c for c in IDS if lookup[c]["is_link"]]
    cumulative = lambda seq: np.cumsum([0]+[int(c in correct) for c in seq]+[0]*(10-len(seq))).tolist()
    return dict(g=row["gold_count"], k=min(row["native_count"],10), native=cumulative(native),
                llm=cumulative(rank), count=0 if reply is None else reply["expected_links_among_candidates"],
                active=reply is not None, judge=len(selected), hits=len(set(selected)&correct),
                probs=probs+[-1]*(10-len(probs)))


class Project:
    def __init__(self, items):
        self.a = {key:np.array([x[key] for x in items]) for key in items[0]}
        self.n = len(items)
        self.index = np.arange(self.n)
        self.g = self.a["g"]
        self.uniform = np.arange(11)

    def sizes(self, order, k):
        return np.broadcast_to(k,(self.n,)) * (self.a["active"] if order=="llm" else 1)

    def score(self, order, k):
        lengths = self.sizes(order,k)
        return scores(self.g,self.a[order][self.index,lengths],lengths)

    def cutoff(self, threshold):
        return (self.a["probs"] >= threshold).sum(axis=1)

    def best(self, order):
        surface = 2*self.a[order]/np.maximum(1,self.g[:,None]+self.uniform)
        # np.argmax breaks ties toward the shortest prefix, including zero.
        return surface.argmax(axis=1)

    def conditions(self, complete, cutoff):
        a = self.a
        out = {"C0":self.score("native",a["k"])}
        if complete:
            out.update(C1=self.score("llm",a["k"]),C2=self.score("native",a["count"]),
                       C3=self.score("llm",a["count"]),C4=scores(self.g,a["hits"],a["judge"]),
                       C5=self.score("llm",self.cutoff(cutoff)))
        for order in ("native","llm") if complete else ("native",):
            uniform = [self.score(order,int(k)) for k in self.uniform]
            opt = int(np.argmax([r["f1"] for r in uniform]))
            out["best_prefix_"+order] = self.score(order,self.best(order))
            out["best_uniform_"+order] = uniform[opt]
            out["best_uniform_"+order]["uniform_k"] = opt
        return out

    def split(self, target):
        a = self.a
        lengths = a["count" if target=="C3" else "judge"]
        # If the model never supplied an order, all model-based conditions propose zero.
        f00 = self.score("native",a["k"])["f1"]
        f10 = self.score("llm",a["k"])["f1"]
        f01 = self.score("native",lengths)["f1"]
        f11 = self.score("llm",lengths)["f1"]
        actual = f11 if target=="C3" else scores(self.g,a["hits"],a["judge"])["f1"]
        rank = ((f10-f00)+(f11-f01))/2
        length = ((f01-f00)+(f11-f10))/2
        assert np.isclose(rank+length+(actual-f11),actual-f00)
        return dict(ranking=rank,length=length,prefix_delta=f11-f00,
                    set_residual=actual-f11,actual_delta=actual-f00)


def exact(diffs):
    d = np.asarray(diffs)
    observed = abs(d.sum())
    return float(np.mean([abs(np.dot(signs,d))>=observed-1e-12 for signs in product((-1,1),repeat=len(d))]))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    adj[order] = np.minimum(1,np.maximum.accumulate(np.array(ps)[order]*np.arange(len(ps),0,-1)))
    return adj


def rho(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(spearmanr(x,y)[0])


def project_sets(names):
    return {"all_13":names,"excluding_prompt_development":[p for p in names if p not in DEV],
            "requirements":[p for p in names if p in REQ],"issues":[p for p in names if p not in REQ]}


def main(baseline):
    folder = HERE/"results"
    folder.mkdir(exist_ok=True)
    manifest = json.loads((HERE/"inputs/manifest.json").read_text())
    labels = HERE/"inputs/evaluation.jsonl"
    assert file_hash(labels)==manifest["artifacts"][labels.name]
    raw = {} if baseline else history(HERE/"raw/requests-responses.jsonl")
    inputs = {(r["project"],r["query_id"]):r for r in load_inputs()}
    evals = {(r["project"],r["query_id"]):r for r in read_rows(labels)}
    assert inputs.keys()==evals.keys() and len(evals)==1691
    names = sorted(manifest["projects"])
    groups = project_sets(names)
    grouped = defaultdict(list)
    alternate = defaultdict(list)
    costs = []
    buckets = defaultdict(list)
    if not baseline:
        expected = {(p,q,v) for p,q in evals for v in ("primary","alternate") if v=="primary" or p in ROBUST}
        if set(raw)-expected:
            raise ValueError("Unexpected prompt in cache")
        missing = [key for key in expected if not finished(raw.get(key,[]),inputs[key[:2]],key[2])]
        if missing:
            raise SystemExit(f"Waiting for {len(missing)} uncached/unfinished judgments; use --baseline-only for C0.")
    for (p,q),row in evals.items():
        if baseline:
            grouped[p].append(memo(row,None))
            continue
        for v in ("primary","alternate") if p in ROBUST else ("primary",):
            events = raw[p,q,v]
            last = events[-1]
            response = parse(last["response"]) if last["event"]=="valid" else None
            (grouped if v=="primary" else alternate)[p].append(memo(row,response))
            buckets[p,v].extend(events)
    for (p,v),events in sorted(buckets.items()):
        outputs = [e for e in events if e["event"] in ("valid","invalid")]
        costs.append(dict(project=p,variant=v,queries=sum(e["event"] in ("valid","exhausted") for e in events),
                          responses=len(outputs),invalid_responses=sum(e["event"]=="invalid" for e in events),
                          exhausted=sum(e["event"]=="exhausted" for e in events),
                          transport_errors=sum(e["event"]=="transport_error" for e in events),
                          input_tokens=sum(e["usage"]["input_tokens"] for e in outputs),
                          cached_input_tokens=sum(e["usage"].get("cached_input_tokens",0) for e in outputs),
                          output_tokens=sum(e["usage"]["output_tokens"] for e in outputs),
                          reasoning_output_tokens=sum(e["usage"].get("reasoning_output_tokens",0) for e in outputs),
                          billing="ChatGPT subscription",money_usd="",first_utc=events[0]["timestamp"],last_utc=events[-1]["timestamp"]))
    projects = {p:Project(items) for p,items in grouped.items()}
    cutoffs = {}
    if not baseline:
        tune = {p:[obj.score("llm",obj.cutoff(t))["f1"] for t in GRID] for p,obj in projects.items()}
        for p in names:
            avg = np.mean([tune[n] for n in names if n!=p],axis=0)
            cutoffs[p] = GRID[np.flatnonzero(np.isclose(avg,max(avg),rtol=0,atol=1e-12))[-1]]
    report = {p:obj.conditions(not baseline,cutoffs.get(p)) for p,obj in projects.items()}
    condition_names = list(report[names[0]])
    condrows = [dict(project=p,condition=c,queries=projects[p].n,threshold=cutoffs.get(p) if c=="C5" else "",
                     **report[p][c]) for p in names for c in condition_names]
    for g,subset in groups.items():
        for c in condition_names:
            condrows.append(dict(project=g,condition=c,queries=sum(projects[p].n for p in subset),
                                 **{m:np.mean([report[p][c][m] for p in subset]) for m in METRICS}))
    name = "conditions-baseline" if baseline else "conditions"
    emit(folder,name,["project","condition","queries",*METRICS,"uniform_k","threshold"],condrows)
    if baseline:
        return
    tests = []
    for g in ("all_13","excluding_prompt_development"):
        sub = groups[g]
        family = []
        for c in ("C1","C2","C3","C4","C5"):
            d = np.array([report[p][c]["f1"]-report[p]["C0"]["f1"] for p in sub])
            family.append(dict(group=g,contrast=c+"-C0",projects=len(sub),mean_difference=d.mean(),
                               wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),
                               losses=int((d< -1e-12).sum()),p=exact(d)))
        for row,adj in zip(family,holm([r["p"] for r in family])):
            tests.append(dict(row,p_holm=adj))
    emit(folder,"tests",list(tests[0]),tests)
    splits = []
    correlations = []
    for p,obj in projects.items():
        for c in ("C3","C4"):
            splits.append(dict(project=p,condition=c,**obj.split(c)))
        for label, ref in (("reference_count_in_top10",obj.a["native"][:,-1]),("best_native_prefix",obj.best("native"))):
            r = rho(obj.a["count"],ref)
            correlations.append(dict(project=p,target=label,rho=r,defined_projects=int(r is not None)))
    for g,sub in groups.items():
        for c in ("C3","C4"):
            rows = [r for r in splits if r["project"] in sub and r["condition"]==c]
            splits.append(dict(project=g,condition=c,**{k:np.mean([r[k] for r in rows]) for k in rows[0] if k not in ("project","condition")}))
        for target in ("reference_count_in_top10","best_native_prefix"):
            valid = [r["rho"] for r in correlations if r["target"]==target and r["project"] in sub and r["rho"] is not None]
            correlations.append(dict(project=g,target=target,rho=np.median(valid) if valid else None,defined_projects=len(valid)))
    robust = []
    for p,items in sorted(alternate.items()):
        z = Project(items)
        f = scores(z.g,z.a["hits"],z.a["judge"])["f1"]
        robust.append(dict(project=p,primary=report[p]["C4"]["f1"],alternate=f,change=f-report[p]["C4"]["f1"]))
    for name,rows in (("split",splits),("count-correlation",correlations),("prompt-sensitivity",robust),("usage",costs)):
        emit(folder,name,list(rows[0]),rows)
    all_f = {r["condition"]:r["f1"] for r in condrows if r["project"]=="all_13"}
    def median_text(target):
        r = next(r for r in correlations if r["target"]==target and r["project"]=="all_13")
        return (f'{r["rho"]:.3f} ({r["defined_projects"]}/13 defined)' if r["rho"] is not None else "undefined")
    change = next(r for r in splits if r["project"]=="all_13" and r["condition"]=="C4")
    c4_test = next(r for r in tests if r["group"]=="all_13" and r["contrast"]=="C4-C0")
    sentences = [
        f'Across 13 equally weighted projects and 1,691 queries, capped CALITRA achieved mean query F1 {all_f["C0"]:.4f}.',
        f'Changing the candidate order alone gave {all_f["C1"]:.4f}, changing the predicted length alone gave {all_f["C2"]:.4f}, and changing both gave {all_f["C3"]:.4f}.',
        f'The Boolean judge achieved {all_f["C4"]:.4f} (paired difference {c4_test["mean_difference"]:+.4f}, Holm-adjusted p = {c4_test["p_holm"]:.4f}), and the transferred probability cutoff achieved {all_f["C5"]:.4f}.',
        f'The Boolean-judge difference comprised {change["ranking"]:+.4f} from ordering, {change["length"]:+.4f} from depth and {change["set_residual"]:+.4f} from selecting a non-prefix set.',
        f'Median project Spearman correlations with predicted count were {median_text("reference_count_in_top10")} for reference links in the shortlist and {median_text("best_native_prefix")} for the best CALITRA prefix length.'
    ]
    (folder/"SUMMARY.md").write_text(" ".join(sentences)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only",action="store_true")
    main(parser.parse_args().baseline_only)

