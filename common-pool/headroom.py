"""Stopping headroom on the five fixed final min--max rankings (RQ3) and the
length-matched split of F1 differences between scorers (RQ4).

Usage, from this directory:
    python headroom.py fixed-rankings/numeric-inputs.zip results/factorial.npz fixed-rankings
    python headroom.py ../native-pools/inputs/heads.zip ../native-pools/inputs/maps.npz ../native-pools/results

Inputs are the numeric heads (pool scores in rank order, cumulative
hits and reference counts) for the thirteen class projects. Reference links of
a target project are used only for evaluation, except in the warm-start rule,
which reads the judgments of a random subset of target queries and is evaluated
on the remaining queries. All analyses here are exploratory.
"""
import csv, io, itertools, os, sys, zipfile
import numpy as np
from scipy.stats import spearmanr

SCORERS = ['BM25', 'Jina', 'Source', 'Enriched', 'Seven']
LABEL = {'BM25': 'BM25', 'Jina': 'Jina', 'Source': 'Source hybrid', 'Enriched': 'Enriched hybrid', 'Seven': 'CALITRA'}
GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
LAMBDAS = [0.5, 1, 1.5, 2, 3, 4, 6, 8]
SIGNS = np.array(list(itertools.product([1.0, -1.0], repeat=13)))


class Project:
    def __init__(self, z, sc):
        self.n = z['size_' + sc if 'size_' + sc in z else 'size'].astype(int)
        self.native_count = z.get('count_' + sc)
        self.g = z['gold'].astype(float)
        self.h = z['hits_' + sc].astype(float)
        head = z['head_' + sc]
        self.s = [head[i, :self.n[i]].astype(float) for i in range(len(self.g))]
        self.rel = [np.diff(self.h[i, :self.n[i] + 1]) for i in range(len(self.g))]

    def f1(self, ks):
        ks = np.minimum(np.asarray(ks, int), self.n)
        h = self.h[np.arange(len(ks)), ks]
        return np.where((self.g > 0) & (ks > 0), 2 * h / np.maximum(ks + self.g, 1), 0.0)

    def f1_at_swapped_depths(self, ks):
        # Native pools differ. Use the complete ordering to honor the donor's
        # depth exactly, including candidates beyond the recipient's nominees.
        ks = np.asarray(ks, int)
        assert np.all((ks >= 0) & (ks < self.h.shape[1]))
        return 2 * self.h[np.arange(len(ks)), ks] / np.maximum(self.g + ks, 1)

    def recall(self, ks):
        ks = np.minimum(np.asarray(ks, int), self.n); ok = self.g > 0
        return (self.h[np.arange(len(ks)), ks][ok] / self.g[ok]).mean()


# ---------------------------------------------------------------- mixtures
def gmm(x, it=100, tol=1e-7):
    """Shared-variance two-component Gaussian mixture, as in the main study."""
    mu = np.percentile(x, [30, 90]).astype(float); pi = 0.15; var = float(x.var()) + 1e-12
    for _ in range(it):
        l0 = (1 - pi) * np.exp(-(x - mu[0]) ** 2 / (2 * var)); l1 = pi * np.exp(-(x - mu[1]) ** 2 / (2 * var))
        g = l1 / np.maximum(l0 + l1, 1e-300)
        pi_n = g.mean()
        mu_n = np.array([((1 - g) * x).sum() / max((1 - g).sum(), 1e-12), (g * x).sum() / max(g.sum(), 1e-12)])
        var_n = max((((1 - g) * (x - mu_n[0]) ** 2) + g * (x - mu_n[1]) ** 2).sum() / len(x), 1e-12)
        done = max(abs(pi_n - pi), *abs(mu_n - mu), abs(var_n - var)) <= tol
        pi, mu, var = pi_n, mu_n, var_n
        if done:
            break
    return pi, mu, var


def post(x, pi, mu, var):
    l0 = (1 - pi) * np.exp(-(x - mu[0]) ** 2 / (2 * var)); l1 = pi * np.exp(-(x - mu[1]) ** 2 / (2 * var))
    return l1 / np.maximum(l0 + l1, 1e-300)


def ef1_prefix(p):
    if not len(p):
        return 0
    c = np.cumsum(p); k = np.arange(1, len(p) + 1)
    return int(np.argmax(2 * c / (k + c[-1]))) + 1


def calibrator(src, nb=20):
    """Binned score-to-relevance map from source projects, made monotone by pool-adjacent violators."""
    edges = np.linspace(0, 1, nb + 1)[1:-1]; num = np.zeros(nb); den = np.zeros(nb)
    for o in src:
        for x, r in zip(o.s, o.rel):
            b = np.digitize(x, edges); np.add.at(num, b, r); np.add.at(den, b, 1)
    blocks = [[(num[i] + 0.5) / (den[i] + 1.0), den[i] + 1.0, 1] for i in range(nb)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del blocks[i + 1]; i = max(i - 1, 0)
        else:
            i += 1
    table = np.concatenate([[v] * n for v, _, n in blocks])
    return lambda x: table[np.digitize(x, edges)]


def prior_shift(p, ps, pt):
    a = (pt / ps) * p; b = ((1 - pt) / (1 - ps)) * (1 - p)
    return a / np.maximum(a + b, 1e-300)


def saerens(plist, ps, it=500):
    allp = np.concatenate(plist); pt = ps
    for _ in range(it):
        new = prior_shift(allp, ps, pt).mean()
        if abs(new - pt) < 1e-10:
            break
        pt = new
    return pt


# ---------------------------------------------------------------- stops
def stops_for(o, src):
    r = {}
    allx = np.concatenate(o.s)
    r['fixed'] = [int((x >= 0.60 - 1e-12).sum()) for x in o.s]
    pi, mu, var = gmm(allx)
    r['em'] = [int((post(x, pi, mu, var) >= 0.5).sum()) for x in o.s]
    if o.native_count is not None:
        r['em'] = o.native_count.tolist()
    inner = allx[(allx > 0) & (allx < 1)]
    pi_i = gmm(inner)
    r['interior'] = [int((post(x, *pi_i) >= 0.5).sum()) for x in o.s]
    r['query_em'] = [int((post(x, *gmm(x)) >= 0.5).sum()) if len(x) and np.ptp(x) > 0 else 0 for x in o.s]
    r['gap'] = [int(np.argmax(x[:-1] - x[1:])) + 1 if len(x) > 1 else len(x) for x in o.s]
    # hierarchical: project components fixed, each query's high-component weight shrunk to the project weight
    kq = []
    for x in o.s:
        pq = pi
        for _ in range(200):
            new = (post(x, pq, mu, var).sum() + 20 * pi) / (len(x) + 20)
            if abs(new - pq) < 1e-10:
                break
            pq = new
        kq.append(int((post(x, pq, mu, var) >= 0.5).sum()))
    r['hier_em'] = kq
    # transferred cutoff and Top-k
    def src_cut(t): return np.mean([q.f1([int((x >= t - 1e-12).sum()) for x in q.s]).mean() for q in src])
    vals = np.array([src_cut(t) for t in GRID]); best = vals.max()
    t = GRID[np.where(vals >= best - 1e-12)[0].max()]
    r['transfer'] = [int((x >= t - 1e-12).sum()) for x in o.s]
    kv = np.array([np.mean([q.f1(np.full(len(q.g), k)).mean() for q in src]) for k in range(1, 51)])
    kk = int(np.where(kv >= kv.max() - 1e-12)[0].min()) + 1
    r['transfer_k'] = [min(kk, n) for n in o.n]
    # transferred calibration
    cal = calibrator(src)
    r['cal_ef1'] = [ef1_prefix(cal(x)) for x in o.s]
    lam_obj = [np.mean([q.f1([int((cal(x) >= 1 / (1 + l)).sum()) for x in q.s]).mean() for q in src]) for l in LAMBDAS]
    lam = LAMBDAS[int(np.argmax(lam_obj))]
    r['cal_thr'] = [int((cal(x) >= 1 / (1 + lam)).sum()) for x in o.s]
    ps = np.mean(np.concatenate([np.concatenate(q.rel) for q in src]))
    base = [cal(x) for x in o.s]; pt = saerens(base, ps)
    r['prior_ef1'] = [ef1_prefix(prior_shift(b, ps, pt)) for b in base]
    # label-aware ceilings
    r['oracle'] = [int(np.argmax([0.0 if o.g[i] == 0 or k == 0 else 2 * o.h[i, k] / (k + o.g[i]) for k in range(o.n[i] + 1)])) for i in range(len(o.g))]
    kb = max(range(1, 51), key=lambda k: (o.f1(np.full(len(o.g), k)).mean(), -k))
    r['best_k'] = [min(kb, n) for n in o.n]
    tb = max(GRID, key=lambda t: (o.f1([int((x >= t - 1e-12).sum()) for x in o.s]).mean(), t))
    r['best_cut'] = [int((x >= tb - 1e-12).sum()) for x in o.s]
    extra = dict(lam=lam, ps=ps, pt=pt, true_rate=np.mean(np.concatenate(o.rel)), cut=t, k=kk)
    # predicted versus observed precision at the calibrated prefix
    sel_p = np.concatenate([b[:k] for b, k in zip(base, r['cal_ef1'])]); sel_r = np.concatenate([rr[:k] for rr, k in zip(o.rel, r['cal_ef1'])])
    extra['pred_prec'] = sel_p.mean(); extra['obs_prec'] = sel_r.mean()
    return r, extra


RULES = [  # key, information, label
    ('em', 'None', 'Project EM'),
    ('hier_em', 'None', 'Query-adjusted project EM'),
    ('fixed', 'None', 'Fixed cutoff 0.60'),
    ('interior', 'None', 'Interior EM'),
    ('query_em', 'None', 'Query EM'),
    ('gap', 'None', 'Largest gap'),
    ('prior_ef1', 'Source labels, target scores', 'Prior-adjusted expected-F1 prefix'),
    ('transfer', 'Source labels', 'Transferred cutoff'),
    ('transfer_k', 'Source labels', 'Transferred Top-k'),
    ('cal_ef1', 'Source labels', 'Calibrated expected-F1 prefix'),
    ('cal_thr', 'Source labels', 'Calibrated cost threshold'),
    ('best_k', 'Target labels', 'Best uniform k (hindsight)'),
    ('best_cut', 'Target labels', 'Best project cutoff (hindsight)'),
    ('oracle', 'Target labels', 'Per-query best prefix'),
]


def signflip(d):
    d = np.asarray(d, float)
    return float((np.abs(SIGNS @ d) >= abs(d.sum()) - 1e-12).mean())


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); out[i] = run
    return out


def write(path, header, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def main(zpath, fpath, outdir):
    Z = zipfile.ZipFile(zpath)
    raw = {n[:-4]: np.load(io.BytesIO(Z.read(n))) for n in sorted(Z.namelist())}
    P = list(raw)
    O = {sc: {p: Project(raw[p], sc) for p in P} for sc in SCORERS}
    K, X = {}, {}
    for sc in SCORERS:
        for p in P:
            K[sc, p], X[sc, p] = stops_for(O[sc][p], [O[sc][q] for q in P if q != p])
    F = {(sc, p, k): O[sc][p].f1(K[sc, p][k]).mean() for sc in SCORERS for p in P for k, _, _ in RULES}
    L = {(sc, p, k): float(np.mean(K[sc, p][k])) for sc in SCORERS for p in P for k, _, _ in RULES}

    # headroom summary and project values
    rows, prow = [], []
    for sc in SCORERS:
        em = np.mean([F[sc, p, 'em'] for p in P]); orc = np.mean([F[sc, p, 'oracle'] for p in P]); cut = np.mean([F[sc, p, 'best_cut'] for p in P])
        for k, info, lab in RULES:
            f = np.mean([F[sc, p, k] for p in P])
            rows.append([sc, k, info, lab, f, np.mean([L[sc, p, k] for p in P]), sum(F[sc, p, k] > F[sc, p, 'em'] + 1e-12 for p in P),
                         (f - em) / (orc - em), (f - em) / (cut - em)])
            prow += [[sc, k, p, F[sc, p, k], L[sc, p, k]] for p in P]
    write(os.path.join(outdir, 'headroom.csv'), ['scorer', 'rule', 'information', 'label', 'f1', 'length', 'projects_above_em', 'share_of_oracle_gap', 'share_of_cutoff_gap'], rows)
    write(os.path.join(outdir, 'headroom-projects.csv'), ['scorer', 'rule', 'project', 'f1', 'length'], prow)

    # exploratory tests
    pairs = [('hier_em', 'em'), ('cal_ef1', 'em'), ('cal_ef1', 'transfer'), ('cal_thr', 'transfer')]
    trows = []
    for sc in SCORERS:
        for a, b in pairs:
            d = np.array([F[sc, p, a] - F[sc, p, b] for p in P])
            trows.append([sc, a, b, d.mean(), int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum()), signflip(d)])
    ph = holm([r[-1] for r in trows])
    trows = [r + [h] for r, h in zip(trows, ph)]
    write(os.path.join(outdir, 'headroom-tests.csv'), ['scorer', 'rule', 'reference', 'delta', 'wins', 'ties', 'losses', 'p_exact', 'p_holm'], trows)

    # calibration and prior estimation
    crow = [[sc, p, X[sc, p]['pred_prec'], X[sc, p]['obs_prec'], X[sc, p]['ps'], X[sc, p]['pt'], X[sc, p]['true_rate'], X[sc, p]['lam'], X[sc, p]['cut'], X[sc, p]['k']] for sc in SCORERS for p in P]
    write(os.path.join(outdir, 'calibration.csv'), ['scorer', 'project', 'predicted_precision', 'observed_precision', 'source_rate', 'estimated_target_rate', 'target_rate', 'lambda', 'transferred_cutoff', 'transferred_k'], crow)

    # per-query signals of link count and of the best prefix length
    srow = []
    for sc in SCORERS:
        for p in P:
            o = O[sc][p]; kopt = np.array(K[sc, p]['oracle'])
            feats = {'pool size': o.n, 'head gap': np.array([x[0] - x[1:5].mean() if len(x) > 1 else 0.0 for x in o.s]),
                     'candidates >= 0.8': np.array([(x >= .8).sum() for x in o.s]), 'candidates >= 0.6': np.array([(x >= .6).sum() for x in o.s]),
                     'mean pool score': np.array([x.mean() if len(x) else np.nan for x in o.s])}
            for name, v in feats.items():
                srow.append([sc, p, name, spearmanr(v, o.g, nan_policy='omit')[0], spearmanr(v, kopt, nan_policy='omit')[0]])
    write(os.path.join(outdir, 'count-signals.csv'), ['scorer', 'project', 'feature', 'rho_reference_count', 'rho_best_prefix'], srow)

    # warm start from a few judged target queries (evaluated on the other queries)
    rng = np.random.default_rng(20261129); wrow = []
    for sc in SCORERS:
        # Every replicate uses the same threshold grid. Tabulate each query
        # once and then index the judged and unjudged rows in each draw.
        depths, fgrid = {}, {}
        for p in P:
            o = O[sc][p]
            depths[p] = np.array([np.searchsorted(-x, -(GRID-1e-12), side='right') for x in o.s])
            fgrid[p] = 2*o.h[np.arange(len(o.g))[:,None], depths[p]] / np.maximum(o.g[:,None]+depths[p], 1)
        for p in P:
            o = O[sc][p]; nq = len(o.g)
            src_curve = np.mean([fgrid[q].mean(axis=0) for q in P if q != p], axis=0)
            ix_tr = np.flatnonzero(src_curve >= src_curve.max()-1e-12)[-1]
            for m, depth in [(5,20),(10,20),(20,10),(20,20)]:
                tr, ws = [], []
                mm = min(m,nq//2)
                inspected = np.minimum(depth,o.n)
                judged_ks = np.minimum(depth,depths[p])
                judged_gold = o.h[np.arange(nq),inspected]
                judged_f = 2*o.h[np.arange(nq)[:,None],judged_ks] / np.maximum(1,judged_gold[:,None]+judged_ks)
                w = mm/(mm+20.0)
                for _ in range(40):
                    lab = rng.choice(nq,size=mm,replace=False); rest=np.setdiff1d(np.arange(nq),lab)
                    obj = (1-w)*src_curve + w*judged_f[lab].mean(axis=0)
                    ix_ws = np.flatnonzero(obj >= obj.max()-1e-12)[-1]
                    tr.append(fgrid[p][rest,ix_tr].mean()); ws.append(fgrid[p][rest,ix_ws].mean())
                wrow.append([sc,p,mm,depth,float(inspected.mean()*mm),np.mean(tr),np.mean(ws)])
    write(os.path.join(outdir, 'warm-start.csv'), ['scorer', 'project', 'queries', 'depth', 'judgments', 'transferred_f1', 'warm_f1'], wrow)

    # reviewer feedback: stop after m consecutive nonreferences, compared with uniform depth at equal effort
    frow = []
    def miss_k(rel, m):
        run = 0
        for j, r in enumerate(rel[:50]):
            run = 0 if r > 0 else run + 1
            if run >= m: return j + 1
        return min(len(rel), 50)
    for sc in SCORERS:
        U = [(np.mean([O[sc][p].n.clip(max=k).mean() for p in P]), np.mean([O[sc][p].recall(np.full(len(O[sc][p].g), k)) for p in P])) for k in range(1, 51)]
        ue, ur = np.array(U).T
        for m in [1, 2, 3, 4, 6, 8]:
            rec = np.mean([O[sc][p].recall([miss_k(r, m) for r in O[sc][p].rel]) for p in P])
            eff = np.mean([np.mean([miss_k(r, m) for r in O[sc][p].rel]) for p in P])
            frow.append([sc, m, eff, rec, float(np.interp(eff, ue, ur))])
    write(os.path.join(outdir, 'feedback.csv'), ['scorer', 'misses', 'effort', 'recall', 'uniform_recall_same_effort'], frow)

    # length-matched split of F1 differences and reversals against MAP
    fz = np.load(fpath); names = list(fz['projects']); models = [tuple(m) for m in fz['models']]
    MAP = {sc: np.array([fz['diag'][names.index(p), models.index(('final', sc, 'minmax')), 0] for p in P]) for sc in SCORERS}
    grow = []
    stop_keys = ['fixed', 'em', 'interior', 'query_em', 'gap', 'hier_em', 'transfer', 'transfer_k', 'cal_ef1', 'cal_thr', 'prior_ef1']
    for k in stop_keys:
        for a, b in itertools.combinations(SCORERS, 2):
            Fa = np.array([F[a, p, k] for p in P]); Fb = np.array([F[b, p, k] for p in P])
            Fa_b = np.array([O[a][p].f1_at_swapped_depths(K[b, p][k]).mean() for p in P]); Fb_a = np.array([O[b][p].f1_at_swapped_depths(K[a, p][k]).mean() for p in P])
            tot = Fa - Fb; rank = 0.5 * ((Fa_b - Fb) + (Fa - Fb_a))
            grow.append([k, a, b, tot.mean(), rank.mean(), (tot - rank).mean(), (Fa_b - Fb).mean(), (Fa - Fb_a).mean(), (MAP[a] - MAP[b]).mean()])
    write(os.path.join(outdir, 'gain-split.csv'), ['stop', 'scorer_a', 'scorer_b', 'delta_f1', 'ranking_part', 'length_part', 'at_b_lengths', 'at_a_lengths', 'delta_map'], grow)


if __name__ == '__main__':
    main(*sys.argv[1:4])
