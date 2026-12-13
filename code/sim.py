"""Trace-driven fluid GPU-cluster simulator for auditing carbon-aware scheduling.

Time is discretised into 1-hour slots aligned with the grid signals. A job occupies
`gpus` GPUs for `dur` hours; occupancy is fluid (a job covering a fraction of a slot
contributes that fraction of GPU-hours to the slot). Capacity: sum of GPU-hours in a
slot <= C.

Policies
  fcfs      : start at the earliest time >= submit with enough capacity (baseline)
  defer     : flexible jobs choose the start in [submit, submit+W] minimising the
              forecast signal integrated over the run (Wiesner et al. 2021 style);
              falls back to FCFS when no candidate in the window fits
  interrupt : flexible jobs (dur>=1h) choose the cheapest whole slots inside
              [submit, submit+dur+W] (suspend-resume); each additional contiguous
              segment adds `ovh` hours of checkpoint/restore GPU time
Inflexible jobs always use FCFS.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _fits(occ, C, s, dur, g):
    # check capacity for job occupying [s, s+dur) with g gpus
    k0 = int(np.floor(s))
    e = s + dur
    k = k0
    while k < e:
        a = max(s, k)
        b = min(e, k + 1.0)
        if occ[k] + g * (b - a) > C + 1e-9:
            return False
        k += 1
    return True


@njit(cache=True)
def _place(occ, s, dur, g, busy_start):
    k0 = int(np.floor(s))
    e = s + dur
    k = k0
    while k < e:
        a = max(s, k)
        b = min(e, k + 1.0)
        occ[k] += g * (b - a)
        k += 1


@njit(cache=True)
def _cost(sig, s, dur):
    k = int(np.floor(s))
    e = s + dur
    c = 0.0
    while k < e:
        a = max(s, k)
        b = min(e, k + 1.0)
        c += sig[k] * (b - a)
        k += 1
    return c


@njit(cache=True)
def _fcfs_start(occ, C, sub, dur, g, T):
    s = sub
    while s + dur < T:
        if _fits(occ, C, s, dur, g):
            return s
        s = np.floor(s) + 1.0
    return -1.0


@njit(cache=True)
def simulate(sub, dur, gpus, flex, C, sig_dec, policy, W, ovh, T):
    """policy: 0 fcfs, 1 defer, 2 interrupt. Returns occ (GPU-h per slot),
    start (first start), finish, n_segments per job."""
    n = sub.shape[0]
    occ = np.zeros(T)
    start = np.full(n, -1.0)
    finish = np.full(n, -1.0)
    nseg = np.zeros(n, np.int32)
    for i in range(n):
        s0 = sub[i]
        d = dur[i]
        g = gpus[i]
        if g > C:
            continue
        if policy == 0 or not flex[i]:
            s = _fcfs_start(occ, C, s0, d, g, T)
            if s >= 0:
                _place(occ, s, d, g, 0.0)
                start[i] = s
                finish[i] = s + d
                nseg[i] = 1
            continue
        if policy == 1:
            # candidates: s0 and slot boundaries within window
            nc = int(W) + 1
            cand = np.empty(nc + 1)
            cost = np.empty(nc + 1)
            m = 0
            cand[m] = s0
            if s0 + d < T:
                cost[m] = _cost(sig_dec, s0, d)
            else:
                cost[m] = 1e18
            m += 1
            b = np.floor(s0) + 1.0
            while b <= s0 + W and b + d < T:
                cand[m] = b
                cost[m] = _cost(sig_dec, b, d)
                m += 1
                b += 1.0
            order = np.argsort(cost[:m])
            placed = False
            for j in range(m):
                s = cand[order[j]]
                if cost[order[j]] >= 1e17:
                    break
                if _fits(occ, C, s, d, g):
                    _place(occ, s, d, g, 0.0)
                    start[i] = s
                    finish[i] = s + d
                    nseg[i] = 1
                    placed = True
                    break
            if not placed:
                s = _fcfs_start(occ, C, s0 + W, d, g, T)
                if s >= 0:
                    _place(occ, s, d, g, 0.0)
                    start[i] = s
                    finish[i] = s + d
                    nseg[i] = 1
            continue
        # policy 2: interruptible, whole-slot granularity
        if d < 1.0:
            s = _fcfs_start(occ, C, s0, d, g, T)
            if s >= 0:
                _place(occ, s, d, g, 0.0)
                start[i] = s
                finish[i] = s + d
                nseg[i] = 1
            continue
        k0 = int(np.floor(s0)) + 1
        k1 = int(np.floor(s0 + d + W))
        if k1 >= T:
            k1 = T - 1
        L = k1 - k0
        need = int(np.ceil(d))
        if L < need:
            s = _fcfs_start(occ, C, s0, d, g, T)
            if s >= 0:
                _place(occ, s, d, g, 0.0)
                start[i] = s
                finish[i] = s + d
                nseg[i] = 1
            continue
        idx = np.empty(L, np.int64)
        vals = np.empty(L)
        q = 0
        for k in range(k0, k1):
            if occ[k] + g <= C + 1e-9:
                idx[q] = k
                vals[q] = sig_dec[k]
                q += 1
        if q < need:
            s = _fcfs_start(occ, C, s0, d, g, T)
            if s >= 0:
                _place(occ, s, d, g, 0.0)
                start[i] = s
                finish[i] = s + d
                nseg[i] = 1
            continue
        o = np.argsort(vals[:q])
        chosen = np.sort(idx[:q][o[:need]])
        segs = 1
        for j in range(1, need):
            if chosen[j] != chosen[j - 1] + 1:
                segs += 1
        # run time with overheads: (segs-1) restores; overhead charged into last slot(s)
        tot = d + (segs - 1) * ovh
        rem = tot
        for j in range(need):
            k = chosen[j]
            use = min(1.0, rem) if j < need - 1 else rem
            # last slot may exceed 1h because of overhead -> spill into next free slot(s)
            if use > 1.0:
                occ[k] += g * 1.0
                rem -= 1.0
                kk = k + 1
                while rem > 1e-12 and kk < T:
                    if occ[kk] + g <= C + 1e-9:
                        u = min(1.0, rem)
                        occ[kk] += g * u
                        rem -= u
                    kk += 1
                chosen[j] = kk - 1
            else:
                occ[k] += g * use
                rem -= use
        start[i] = chosen[0]
        finish[i] = chosen[need - 1] + 1.0
        nseg[i] = segs
    return occ, start, finish, nseg


def account(occ, C, sig, p_busy, p_idle, pue, t0, t1):
    """Emissions (tCO2) over slots [t0,t1). occ in GPU-h per slot; powers in kW per GPU."""
    o = occ[t0:t1]
    s = sig[t0:t1]
    dyn = (o * p_busy * pue * s).sum() / 1000.0               # job energy only (MWh*t/MWh)
    idle_on = ((C - o) * p_idle * pue * s).sum() / 1000.0      # always-on idle draw
    e_job = (o * p_busy * pue).sum() / 1000.0
    e_idle = ((C - o) * p_idle * pue).sum() / 1000.0
    return dyn, idle_on, e_job, e_idle


@njit(cache=True)
def simulate_gated(sub, dur, gpus, flex, C, sigs, delta, W, T):
    """Agreement-gated deferral: a flexible job is moved from its FCFS-feasible
    immediate start only to a candidate start that is cheaper by at least a
    fraction `delta` under EVERY signal in `sigs` (m x T, e.g. AEF forecast and
    two MEF estimates). Among admissible candidates, choose the lowest mean
    normalised cost. Otherwise run as FCFS."""
    n = sub.shape[0]
    m = sigs.shape[0]
    occ = np.zeros(T)
    start = np.full(n, -1.0)
    finish = np.full(n, -1.0)
    nseg = np.zeros(n, np.int32)
    for i in range(n):
        s0 = sub[i]; d = dur[i]; g = gpus[i]
        if g > C:
            continue
        s_now = _fcfs_start(occ, C, s0, d, g, T)
        if s_now < 0:
            continue
        best = s_now
        if flex[i] and s_now + d < T:
            base = np.empty(m)
            for j in range(m):
                base[j] = _cost(sigs[j], s_now, d)
            bestv = 1.0
            b = np.floor(s0) + 1.0
            while b <= s0 + W and b + d < T:
                if b != s_now:
                    ok = True
                    tot = 0.0
                    for j in range(m):
                        c = _cost(sigs[j], b, d)
                        if base[j] > 0:
                            r = c / base[j]
                        else:
                            r = 1.0 if c <= 0 else 2.0
                        if r > 1.0 - delta:
                            ok = False
                            break
                        tot += r
                    if ok and tot / m < bestv and _fits(occ, C, b, d, g):
                        bestv = tot / m
                        best = b
                b += 1.0
        _place(occ, best, d, g, 0.0)
        start[i] = best; finish[i] = best + d; nseg[i] = 1
    return occ, start, finish, nseg
