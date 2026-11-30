"""Minimal NSGA-II (Deb et al. 2002) for a few variables and two or more
objectives, with constrained domination. All objectives are MINIMISED.

fun(x) -> (f, cv): f = objective vector, cv = total constraint violation
(0 = feasible, > 0 = infeasible; larger is worse)."""
import numpy as np


def _dominates(fa, cva, fb, cvb):
    if cva > 0 or cvb > 0:                    # feasible beats infeasible; less violation wins
        return cva < cvb
    return bool(np.all(fa <= fb) and np.any(fa < fb))


def non_dominated_sort(F, cv):
    n = len(F)
    S = [[] for _ in range(n)]
    cnt = np.zeros(n, int)
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(F[p], cv[p], F[q], cv[q]):
                S[p].append(q)
            elif _dominates(F[q], cv[q], F[p], cv[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(F, idx):
    d = np.zeros(len(idx))
    for m in range(F.shape[1]):
        order = np.argsort(F[idx, m])
        d[order[0]] = d[order[-1]] = np.inf
        span = F[idx[order[-1]], m] - F[idx[order[0]], m]
        if span <= 0:
            continue
        for k in range(1, len(idx) - 1):
            d[order[k]] += (F[idx[order[k + 1]], m] - F[idx[order[k - 1]], m]) / span
    return d


def _sbx(p1, p2, lb, ub, rng, eta):
    c1, c2 = p1.copy(), p2.copy()
    for i in range(len(p1)):
        if rng.random() < 0.5 and abs(p1[i] - p2[i]) > 1e-12:
            u = rng.random()
            beta = (2 * u) ** (1 / (eta + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta + 1))
            c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
            c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
    return np.clip(c1, lb, ub), np.clip(c2, lb, ub)


def _poly_mutation(x, lb, ub, rng, eta, pm):
    x = x.copy()
    for i in range(len(x)):
        if rng.random() < pm:
            u = rng.random()
            d = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            x[i] = x[i] + d * (ub[i] - lb[i])
    return np.clip(x, lb, ub)


def nsga2(fun, lb, ub, pop=40, gens=50, seed=1, x0=None, log=print,
          eta_c=15.0, eta_m=20.0):
    """Returns (X, F, cv, archive); the first three describe the final population,
    archive is the list of every evaluated (x, f, cv)."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    n = len(lb)
    archive, cache = [], {}

    def evaluate(x):
        key = tuple(np.round(x, 9))
        if key not in cache:
            f, cv = fun(x)
            cache[key] = (np.asarray(f, float), float(cv))
            archive.append((x.copy(), cache[key][0], cache[key][1]))
        return cache[key]

    X = lb + rng.random((pop, n)) * (ub - lb)
    if x0 is not None:
        for k, xs in enumerate(np.atleast_2d(x0)[:pop]):
            X[k] = np.clip(xs, lb, ub)
    res = [evaluate(x) for x in X]
    F, cv = np.array([r[0] for r in res]), np.array([r[1] for r in res])

    def rank_crowd(F, cv):
        rank = np.zeros(len(F), int)
        crowd = np.zeros(len(F))
        fronts = non_dominated_sort(F, cv)
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = crowding_distance(F, np.array(fr))
        return rank, crowd, fronts

    rank, crowd, _ = rank_crowd(F, cv)
    for g in range(gens):
        def pick():
            a, b = rng.integers(0, pop, 2)
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            return a if crowd[a] >= crowd[b] else b
        kids = []
        while len(kids) < pop:
            c1, c2 = _sbx(X[pick()], X[pick()], lb, ub, rng, eta_c)
            kids += [_poly_mutation(c, lb, ub, rng, eta_m, 1.0 / n) for c in (c1, c2)]
        kids = np.array(kids[:pop])
        kr = [evaluate(x) for x in kids]
        Xu = np.vstack([X, kids])
        Fu = np.vstack([F, [r[0] for r in kr]])
        cvu = np.concatenate([cv, [r[1] for r in kr]])
        fronts = non_dominated_sort(Fu, cvu)
        chosen = []
        for fr in fronts:
            if len(chosen) + len(fr) <= pop:
                chosen += fr
            else:
                d = crowding_distance(Fu, np.array(fr))
                chosen += [fr[i] for i in np.argsort(-d)[:pop - len(chosen)]]
                break
        X, F, cv = Xu[chosen], Fu[chosen], cvu[chosen]
        rank, crowd, _ = rank_crowd(F, cv)
        n_feas = int(np.sum(cv == 0))
        log(f"  generation {g + 1}/{gens}: {len(archive)} evaluations, "
            f"{n_feas} feasible, first front {int(np.sum(rank == 0))}")
    return X, F, cv, archive
