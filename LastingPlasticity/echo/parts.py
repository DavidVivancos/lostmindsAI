"""The learner's parts: each acts on the update at fixed points of every step (see core.py for the hook points).
  Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
   How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
   Artificiology Research: https://artificiology.com/
   Code: https://github.com/DavidVivancos/lostmindsai
Standard methods (re-implemented at batch size 1 from their published descriptions):
    SEWC            streaming elastic weight consolidation (as used by Elsayed & Mahmood 2024): a running Fisher
                    and a running weight anchor; g += min(lam F, cap) (w - anchor)
    CBP             continual backprop (Dohare et al. 2024): replace the least useful mature units, a few at a time
    L2              weight decay
    RestWhenSure    skip the update when the probability given to the true class exceeds `rate` (found by the
                    search's rule box as a formula over the learner's senses; a relative of mistake-driven learning)
Parts translated from minds of the Encyclopedia of Lost Minds (the mind's number and name in each docstring):
    Recenter (57), Thread (50), Witness (21), Coherence (18), Irja (197), Computus (192), Bouleusis (194),
    Thabat (218), Mioni (241), Zad (260), Hadiqa (282); the gate of mind 328 (al-Tusi's couple) is core.Gate.
Each class carries its unit keyword as KEY: LMnnnn.name for a mind's unit (LM0057.recenter), STD.name for a standard
method (STD.sewc), NAS.name for the search's own finds (NAS.restwhensure). The registry is units.py.
"""
import math

import numpy as np

from .core import FrozenLook, Plugin, SurpriseMeter, need_ctx, outer_into, sizes, softmax


# ----------------------------------------------------------------------------- the loss-change detector
class Senses(Plugin):
    """Shared by Recenter and Witness: a detector of lasting rises of the loss (one-sided CUSUM). Every example adds
    (loss - slow mean) / (usual deviation), clipped to [-2, 4], less an allowance `drift`; the sum never goes below
    zero, and a change is declared when it passes `h` (after 200 examples, at most once per `hold` examples)."""
    KEY = 'STD.senses'
    name = '_senses'
    STAGE = -1

    def __init__(self, hold=20, h=25.0, drift=0.5, track=0.005):
        self.hold, self.h, self.drift, self.track = int(hold), float(h), float(drift), float(track)

    def init(self, L, rng):
        if getattr(self, 'ready', False):
            return
        self.ready = True
        L.senses = self
        self.change, self.since, self.n_changes = False, 10 ** 9, 0
        self.cs, self.c_mean, self.c_dev, self.c_fast, self.c_n = 0.0, None, 0.5, 0.0, 0

    def on_forward(self, L):
        v = L.loss
        self.change = False
        self.since += 1
        if self.c_mean is None:
            self.c_mean = self.c_fast = v
            self.c_dev = abs(v) * 0.5 + 1e-3
        d = v - self.c_mean
        z = d / (self.c_dev + 1e-8)
        self.c_fast += 0.05 * (v - self.c_fast)
        self.c_mean += self.track * d
        if abs(z) < 3.0:                          # a shock does not count as the usual deviation
            self.c_dev += self.track * (abs(d) - self.c_dev)
        self.c_n += 1
        if self.c_n > 200 and self.since > self.hold:
            self.cs = max(0.0, self.cs + min(4.0, max(-2.0, z)) - self.drift)
            if self.cs > self.h:
                self.change = True
                self.n_changes += 1
                self.since = 0
                self.cs = 0.0
                self.c_mean = self.c_fast         # the present level is the new normal

    def stats(self):
        return {'changes_seen': self.n_changes}


def senses(L):
    """The learner's Senses (created on first request; call inside a part's init)."""
    s = getattr(L, 'senses', None)
    if s is None:
        s = Senses()
        L.plugins.append(s)         # the learner sorts it to its place once every part is initialised
        s.init(L, None)
    return s


def _where(L, where):
    if where == 'body':
        return L.weights(hidden_only=True)
    if where == 'head':
        return [(o, n) for o, n in L.weights() if o is L.head]
    return L.weights()


# ----------------------------------------------------------------------------- standard methods
class SEWC(Plugin):
    """Streaming EWC: F <- bf F + (1 - bf) g^2 ; anchor <- bw anchor + (1 - bw) w ; g += min(lam F, cap) (w - anchor).
    every = k > 1: the importance and the anchor are refreshed every k learned examples (with bf^k and bw^k) and the
    coefficient min(lam F, cap) is kept in between. `where`: 'head' (read-out), 'body' (hidden layers) or 'all'.
    `mask` (set by Thabat) multiplies the coefficient weight by weight."""
    KEY = 'STD.sewc'
    name = 'sewc'
    STAGE = 0
    LOSS = True

    def __init__(self, lam=100.0, beta_f=0.999, beta_w=0.999, every=1, where='all'):
        self.lam, self.bf, self.bw = float(lam), float(beta_f), float(beta_w)
        self.every = max(1, int(every))
        self.where = str(where)

    def init(self, L, rng):
        self.targets = _where(L, self.where)
        self.F = [np.zeros_like(o.p[n]) for o, n in self.targets]
        self.anchor = [o.p[n].copy() for o, n in self.targets]
        self.cap = 0.5 / max(float(getattr(L.stepper, 'lr', 0.01)), 1e-12)
        self.t1 = [np.empty_like(F) for F in self.F]
        self.t2 = [np.empty_like(F) for F in self.F]
        self.C = [np.zeros_like(F) for F in self.F] if self.every > 1 else None
        self.mask = None
        self.n = 0

    def on_grads(self, L):
        lam, bf, bw = self.lam, self.bf, self.bw
        mask = self.mask
        if self.every == 1 or L.checking:
            for k, (o, n) in enumerate(self.targets):
                g, p, F, A, t, u = o.g[n], o.p[n], self.F[k], self.anchor[k], self.t1[k], self.t2[k]
                if not L.checking:
                    np.multiply(g, g, out=t)
                    t *= (1.0 - bf)
                    F *= bf
                    F += t
                    np.multiply(p, (1.0 - bw), out=t)
                    A *= bw
                    A += t
                np.multiply(F, lam, out=t)
                np.minimum(t, self.cap, out=t)
                if mask is not None:
                    t *= mask[k]
                np.subtract(p, A, out=u)
                t *= u
                g += t
            return
        self.n += 1
        refresh = (self.n % self.every) == 1
        kf, kw = bf ** self.every, bw ** self.every
        for k, (o, n) in enumerate(self.targets):
            g, p, F, A, t, C = o.g[n], o.p[n], self.F[k], self.anchor[k], self.t1[k], self.C[k]
            if refresh:
                np.multiply(g, g, out=t)
                t *= (1.0 - kf)
                F *= kf
                F += t
                np.multiply(p, (1.0 - kw), out=t)
                A *= kw
                A += t
                np.multiply(F, lam, out=C)
                np.minimum(C, self.cap, out=C)
                if mask is not None:
                    C *= mask[k]
            np.subtract(p, A, out=t)
            t *= C
            g += t

    def aux_loss(self, L):
        tot = 0.0
        for k, (o, n) in enumerate(self.targets):
            c = np.minimum(self.lam * self.F[k].astype(np.float64), self.cap)
            if self.mask is not None:
                c = c * self.mask[k]
            tot += 0.5 * float(np.sum(c * (o.p[n].astype(np.float64) - self.anchor[k]) ** 2))
        return tot

    def on_unit_reset(self, L, l, j):
        pos = {L.pindex(o, n): k for k, (o, n) in enumerate(self.targets)}
        for i, sl in L.unit_slices(l, j):
            k = pos.get(i)
            if k is not None:
                o, n = self.targets[k]
                self.F[k][sl] = 0
                self.anchor[k][sl] = o.p[n][sl]
                if self.C is not None:
                    self.C[k][sl] = 0

    def tiny(self):
        return self.F

    def n_state(self):
        return 2 * sizes(self.F) + (sizes(self.C) if self.C is not None else 0)


class CBP(Plugin):
    """Continual backprop. Every unit keeps a running utility |a - mean a| * sum|outgoing w| / sum|incoming w|; among
    units older than `maturity`, a share `rate` per step is replaced, lowest utility first."""
    KEY = 'STD.cbp'
    name = 'cbp'
    STAGE = 0

    def __init__(self, rate=1e-4, maturity=100, decay=0.99, bias_fix=True, refresh=16):
        self.rate, self.maturity, self.decay = float(rate), int(maturity), float(decay)
        self.bias_fix, self.refresh = bool(bias_fix), int(refresh)

    def init(self, L, rng):
        self.fidx = [lay.unit_feats() for lay in L.layers]
        self.util = [np.zeros(lay.n_units) for lay in L.layers]
        self.mean = [np.zeros(f.shape) for f in self.fidx]
        self.age = [np.zeros(lay.n_units, np.int64) for lay in L.layers]
        self.acc = [0.0 for _ in L.layers]
        self.outmag = [None for _ in L.layers]
        self.inmag = [None for _ in L.layers]
        self.replaced = 0

    def _refresh(self, L, l):
        lay, nxt = L.layers[l], L.next_of(l)
        om = np.zeros(lay.n_out)
        for name in nxt.in_mats:
            arr = nxt.p[name]
            om = om + (np.abs(arr).reshape(arr.shape[0], -1).sum(axis=1) if arr.ndim >= 2 else np.abs(arr))
        self.outmag[l] = om[self.fidx[l]]
        self.inmag[l] = np.abs(lay.p['W']).sum(axis=0).astype(np.float64) + 1e-12

    def after_step(self, L):
        d = self.decay
        for l, lay in enumerate(L.layers):
            if self.outmag[l] is None or L.t % self.refresh == 0:
                self._refresh(L, l)
            a = lay.a[self.fidx[l]]                       # (units, features per unit)
            m = self.mean[l]
            m *= d
            m += (1.0 - d) * a
            age = self.age[l]
            age += 1
            bc = 1.0 - d ** age
            contrib = (np.abs(a - m / bc[:, None]) * self.outmag[l]).sum(axis=1)
            u = self.util[l]
            u *= d
            u += (1.0 - d) * (contrib / self.inmag[l])
            ne = int(np.count_nonzero(age > self.maturity))
            if ne == 0:
                continue
            self.acc[l] += self.rate * ne
            while self.acc[l] >= 1.0:
                self.acc[l] -= 1.0
                elig = age > self.maturity
                if not elig.any():
                    break
                j = int(np.argmin(np.where(elig, u / bc, np.inf)))
                fix = list(m[j] / bc[j]) if self.bias_fix else None
                L.reset_unit(l, j, bias_fix=fix)
                u[j] = 0.0
                m[j] = 0.0
                age[j] = 0
                bc[j] = 1.0
                self.replaced += 1
                self._refresh(L, l)

    def stats(self):
        return {'cbp_replaced': self.replaced}

    def n_state(self):
        return sizes(self.util) + sizes(self.mean) + sizes(self.age)


class L2(Plugin):
    """g += lam * w on the chosen weight matrices."""
    KEY = 'STD.l2'
    name = 'l2'
    LOSS = True

    def __init__(self, lam=1e-4, where='all'):
        self.lam, self.where = float(lam), str(where)

    def init(self, L, rng):
        self.targets = _where(L, self.where)

    def on_grads(self, L):
        lam = self.lam
        for o, n in self.targets:
            o.g[n] += lam * o.p[n]

    def aux_loss(self, L):
        return 0.5 * self.lam * sum(float(np.sum(o.p[n].astype(np.float64) ** 2)) for o, n in self.targets)


class RestWhenSure(Plugin):
    """Skip the update of an example on which the learner already gives the true class a probability above `rate`.
    Found on day 3 by the search's rule box (a rule is a formula over the learner's senses and one action; this one is
    score = conf, action = gate)."""
    KEY = 'NAS.restwhensure'
    name = 'rule'
    STAGE = 2

    def __init__(self, rate=0.95):
        self.rate = float(rate)

    def init(self, L, rng):
        senses(L)
        self.done = 0

    def skip(self, L):
        if L.checking:
            return False
        v = float(L.conf_probs[L.y])
        if (v if math.isfinite(v) else 0.0) > self.rate:
            self.done += 1
            return True
        return False

    def stats(self):
        return {'rested': self.done}


# ----------------------------------------------------------------------------- parts from the minds
class Recenter(Plugin):
    """Mind 57, Protagoras: when the loss detector declares a change, the standpoint layer re-takes its measure
    `boost` times faster for `settle` examples."""
    KEY = 'LM0057.recenter'
    name = 'recenter'
    STAGE = 1

    def __init__(self, boost=10.0, settle=300):
        self.boost, self.settle = float(boost), int(settle)

    def init(self, L, rng):
        self.S = senses(L)
        self.count = 0

    def after_step(self, L):
        if self.S.change:
            self.count += 1
            for lay in L.layers:
                if hasattr(lay, 'recenter'):
                    lay.recenter(self.boost, self.settle)

    def stats(self):
        return {'recenter_count': self.count}


class Thread(Plugin):
    """Mind 50, Zengzi (the one thread): an auxiliary duty on the last hidden layer. A small tanh bottleneck (width
    `width`) reconstructs the raw input from it, with weight lam * gain / 784; the gain rises toward `audit` while the
    reconstruction error is above its long-run level. Its arrays are trained but never enter a prediction."""
    KEY = 'LM0050.thread'
    name = 'thread'
    STAGE = 1
    LOSS = True
    AUX_PARAMS = True

    def __init__(self, width=12, lam=0.05, audit=2.0, tlr=1.0):
        self.width, self.lam, self.audit, self.tlr = max(2, int(width)), float(lam), float(audit), float(tlr)

    def init(self, L, rng):
        self.l = len(L.layers) - 1
        n = L.layers[self.l].n_out
        dt = L.dtype
        r = self.width
        self.p = {'E': (rng.standard_normal((n, r)) * math.sqrt(1.0 / n)).astype(dt), 'e': np.zeros(r, dt),
                  'D': (rng.standard_normal((r, 784)) * math.sqrt(1.0 / r)).astype(dt), 'd': np.zeros(784, dt)}
        self.g = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.roles = {k: 'aux' for k in self.p}
        self.lr_mult = {k: self.tlr * 784.0 / max(self.lam, 1e-6) for k in self.p}   # the duty learns at its own pace
        self.err_f = self.err_s = None
        self.gain = 1.0
        self.frozen_gain = None

    def _weight(self, L):
        if L.checking and self.frozen_gain is not None:
            return self.lam * self.frozen_gain
        return self.lam * self.gain

    def _forward(self, a, x):
        h = np.tanh(a @ self.p['E'] + self.p['e'])
        xr = h @ self.p['D'] + self.p['d']
        return h, xr, xr - x

    def on_backward(self, L, l, da):
        if l != self.l:
            return da
        a = L.layers[l].a
        x = L.x
        h, xr, r = self._forward(a, x)
        w = self._weight(L) / 784.0
        dr = (w * r).astype(L.dtype)
        self.g['d'][:] = dr
        outer_into(h, dr, self.g['D'])
        dh = (self.p['D'] @ dr) * (1.0 - h * h)
        self.g['e'][:] = dh
        outer_into(a, dh, self.g['E'])
        if not L.checking:
            e = float(r @ r) / 784.0
            if self.err_s is None:
                self.err_f = self.err_s = e
            self.err_f += 0.05 * (e - self.err_f)
            self.err_s += 0.002 * (e - self.err_s)
            self.gain = 1.0 + (self.audit - 1.0) * min(1.0, max(0.0, self.err_f / (self.err_s + 1e-9) - 1.0))
        return da + (self.p['E'] @ dh).astype(da.dtype)

    def aux_loss(self, L):
        a = L.x
        for lay in L.layers[:self.l + 1]:
            a = lay.forward(a, False)
        h, xr, r = self._forward(a, L.x)
        return 0.5 * self._weight(L) * float(r @ r) / 784.0

    def freeze(self, L):
        self.frozen_gain = self.gain

    def on_unit_reset(self, L, l, j):
        if l == self.l:
            for f in L.layers[l].feat_of_unit(j):
                self.p['E'][f] = 0

    def stats(self):
        return {'thread_gain': self.gain}

    def n_state(self):
        return int(sum(v.size for v in self.p.values()))


class Witness(Plugin):
    """Mind 21, Yajnavalkya (the witness): at every change declared by the loss detector, each hidden unit's share of
    the update becomes clip((how far its incoming weights moved lately / layer mean) ** gamma, lo, hi), where "lately"
    is an exponential average (rho) of the movement between declarations. Units that had to change most keep learning
    fastest; units that held still are held."""
    KEY = 'LM0021.witness'
    name = 'witness'
    STAGE = 2

    def __init__(self, gamma=0.5, rho=0.7, lo=0.2, hi=3.0):
        self.gamma, self.rho, self.lo, self.hi = float(gamma), float(rho), float(lo), float(hi)

    def init(self, L, rng):
        self.S = senses(L)
        self.targets = L.weights(hidden_only=True)
        self.last = [o.p[n].copy() for o, n in self.targets]
        self.need = [np.zeros_like(o.p[n]) for o, n in self.targets]
        self.seen = 0

    def _relearn(self, L):
        self.seen += 1
        for k, (o, n) in enumerate(self.targets):
            w = o.p[n]
            v = self.need[k]
            v *= L.dtype(self.rho)
            v += L.dtype(1.0 - self.rho) * np.abs(w - self.last[k])
            self.last[k][:] = w
            if w.ndim == 2 and w.shape[1] == o.n_units and n in o.in_mats:
                u = v.mean(axis=0, dtype=np.float64)
                m = np.clip((u / (u.mean() + 1e-12)) ** self.gamma, self.lo, self.hi)
                o.set_scale('witness', m.astype(L.dtype))

    def on_grads(self, L):
        if L.checking:
            return
        if self.S.change:
            self._relearn(L)

    def stats(self):
        return {'witness_changes': self.seen}

    def n_state(self):
        return sizes(self.last) + sizes(self.need)


class Coherence(Plugin):
    """Mind 18, Zoroaster (good thought, good word, good deed): a small read-out on the first hidden layer (the
    thought) is trained toward the label (weight mu) and toward the learner's own final answer (weight kappa), and its
    error shapes the first layer, which is pressed to already contain what the last layer will say."""
    KEY = 'LM0018.coherence'
    name = 'coherence'
    AUX_PARAMS = True

    def __init__(self, mu=0.1, kappa=0.1):
        self.mu, self.kappa = float(mu), float(kappa)

    def init(self, L, rng):
        n0 = L.layers[0].n_out
        nc = L.head.n_class
        self.p = {'T': np.zeros((n0, nc), L.dtype), 'tb': np.zeros(nc, L.dtype)}
        self.g = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.roles = {'T': 'aux', 'tb': 'aux'}
        self.frozen = None

    def _thought(self, L):
        a = L.layers[0].a
        return a, softmax(a @ self.p['T'] + self.p['tb'])

    def on_backward(self, L, l, da):
        if l != 0:
            return da
        a, pt = self._thought(L)
        deed = self.frozen if self.frozen is not None else L.probs
        d = (self.mu + self.kappa) * pt - self.kappa * deed
        d[L.y] -= self.mu
        d = d.astype(L.dtype)
        outer_into(a, d, self.g['T'])
        self.g['tb'][:] = d
        return da + self.p['T'] @ d

    def aux_loss(self, L):
        _, pt = self._thought(L)
        deed = self.frozen if self.frozen is not None else L.probs
        lp = np.log(pt + 1e-300)
        return -self.mu * float(lp[L.y]) - self.kappa * float(deed @ lp)

    def freeze(self, L):
        self.frozen = np.array(L.probs, dtype=np.float64)

    def n_state(self):
        return sizes(self.p.values())


class Irja(Plugin):
    """Mind 197, Abu Hanifa (irja': defer judgement of an unclear case): while the evidence is unsettled - the loss is
    surprised, or recent accuracy is below its long-run level - the SEWC parts write nothing into their importance or
    their anchor (their betas are set to 1); the record is written again only in settled stretches."""
    KEY = 'LM0197.irja'
    name = 'irja'
    STAGE = -1                      # before streaming EWC writes its record

    def __init__(self, k=1.0, hold=300, slack=0.02, fast=0.02, slow=0.002):
        self.k, self.hold, self.slack, self.fast, self.slow = float(k), int(hold), float(slack), float(fast), float(slow)

    def init(self, L, rng):
        self.sewc = [pl for pl in L.plugins if getattr(pl, 'name', '') == 'sewc']
        self.orig = [(pl.bf, pl.bw) for pl in self.sewc]
        self.meter = SurpriseMeter(fast=0.05, slow=0.002, k=self.k, hold=1, warm=500)
        self.af, self.as_, self.quiet = 0.5, 0.5, 0
        self.settled, self.n, self.n_set = True, 0, 0

    def on_grads(self, L):
        if L.checking or not self.sewc:
            return
        self.n += 1
        self.meter.update(float(L.loss))
        c = 1.0 if L.correct else 0.0
        self.af += self.fast * (c - self.af)
        self.as_ += self.slow * (c - self.as_)
        hot = self.meter.n > 500 and self.meter.gap > self.k
        self.quiet = 0 if hot else self.quiet + 1
        settled = self.quiet >= self.hold and self.af >= self.as_ - self.slack
        if settled != self.settled:
            for pl, (bf, bw) in zip(self.sewc, self.orig):
                pl.bf, pl.bw = (bf, bw) if settled else (1.0, 1.0)
            self.settled = settled
        self.n_set += 1 if settled else 0

    def stats(self):
        return {'irja_settled': self.n_set / max(1, self.n)}


class Computus(Plugin):
    """Mind 192, Bede (the reckoning of time): the learner notes lasting surprises of its loss and keeps the intervals
    between them; when they agree (concordance >= need), the read-out learns (1 + boost) times faster shortly before and
    after the expected change and (1 - calm) times as fast in the quiet middle third of the cycle."""
    KEY = 'LM0192.computus'
    name = 'computus'
    STAGE = 2

    def __init__(self, k=1.0, gap=200, tol=0.1, need=0.6, lead=60, after=150, boost=1.5, calm=0.3):
        self.k, self.gap, self.tol, self.need = float(k), int(gap), float(tol), float(need)
        self.lead, self.after, self.boost, self.calm = int(lead), int(after), float(boost), float(calm)

    def init(self, L, rng):
        self.meter = SurpriseMeter(fast=0.05, slow=0.002, k=self.k, hold=1, warm=500)
        self.events, self.errs = [], []
        self.quiet, self.n = 0, 0
        self.P, self.conc, self.lag = 0.0, 0.0, 0.0
        self.n_up = 0

    def _table(self):
        if len(self.events) < 4:
            self.P, self.conc = 0.0, 0.0
            return
        iv = np.diff(self.events[-7:])
        P = float(np.median(iv))
        self.P = P
        self.conc = float(np.mean(np.abs(iv - P) <= self.tol * P)) if P > 0 else 0.0
        self.lag = float(np.median(self.errs[-6:])) if self.errs else 0.0

    def on_grads(self, L):
        if L.checking:
            return
        self.n += 1
        self.meter.update(float(L.loss))
        hot = self.meter.n > 500 and self.meter.gap > self.k
        if hot and self.quiet >= self.gap:
            if self.P > 0 and self.events:
                self.errs.append(self.n - (self.events[-1] + self.P))
            self.events.append(self.n)
            self.events = self.events[-12:]
            self.errs = self.errs[-12:]
            self._table()
        self.quiet = 0 if hot else self.quiet + 1
        if self.P <= 0 or self.conc < self.need or not self.events:
            return
        ph = self.n - self.events[-1]
        due = self.P + self.lag
        if due - self.lead <= ph <= due + self.after or ph <= self.after:
            f, self.n_up = 1.0 + self.boost, self.n_up + 1
        elif self.P / 3.0 <= ph <= 2.0 * self.P / 3.0:
            f = 1.0 - self.calm
        else:
            return
        h = L.head
        for n in h.g:
            h.g[n] *= h.g[n].dtype.type(f)

    def stats(self):
        return {'computus_period': self.P, 'computus_up': self.n_up / max(1, self.n)}


class Bouleusis(Plugin):
    """Mind 194, John of Damascus (deliberation is the mark of ignorance): after the step, if the loss surprise
    z > zthr, the learner takes n = min(kmax, floor(z / zthr)) extra steps on the same example, the i-th at the step
    times half^i. The prediction of the example stays the one made before its label was seen."""
    KEY = 'LM0194.bouleusis'
    name = 'bouleusis'
    STAGE = 9

    def __init__(self, zthr=2.5, kmax=2, half=0.5):
        self.zthr, self.kmax, self.half = float(zthr), int(kmax), float(half)

    def init(self, L, rng):
        self.meter = SurpriseMeter(fast=0.05, slow=0.002, k=2.0, hold=1, warm=500)
        self.inner = False
        self.n, self.extra = 0, 0

    def after_step(self, L):
        if L.checking or self.inner:
            return
        self.n += 1
        z = self.meter.update(float(L.loss))
        if not math.isfinite(z) or self.meter.n <= 500 or z <= self.zthr or self.kmax <= 0:
            return
        k = min(self.kmax, int(math.floor(z / self.zthr)))
        stp = L.stepper
        lr0 = stp.lr
        kept = (L.correct, L.loss, L.probs)
        self.inner = True
        try:
            x, y = L.x, L.y
            for i in range(k):
                stp.lr = lr0 * self.half ** (i + 1)
                L.step(x, y)
                self.extra += 1
        finally:
            stp.lr = lr0
            self.inner = False
            L.correct, L.loss, L.probs = kept

    def stats(self):
        return {'bouleusis_extra': self.extra / max(1, self.n)}


class Thabat(Plugin):
    """Mind 218, al-Kindi (want only what cannot be lost): every `every` learned examples each SEWC importance F is
    compared with its own long record R <- R + beta (F - R); the consolidation of each weight is multiplied by
    min(F, R) / max(F, R), so a weight is protected only as far as its importance has been steady."""
    KEY = 'LM0218.thabat'
    name = 'thabat'
    STAGE = 0

    def __init__(self, every=64, beta=0.05, power=1.0):
        self.every, self.beta, self.power = max(1, int(every)), float(beta), float(power)

    def init(self, L, rng):
        self.sewc = [pl for pl in L.plugins if getattr(pl, 'name', '') == 'sewc']
        self.R = [[F.astype(np.float32).copy() for F in pl.F] for pl in self.sewc]
        self.t, self.k, self.kept = 0, 0, 0.0

    def after_step(self, L):
        if L.checking or not self.sewc:
            return
        self.t += 1
        if self.t % self.every:
            return
        for pl, Rs in zip(self.sewc, self.R):
            masks = []
            for F, R in zip(pl.F, Rs):
                R += self.beta * (F - R)
                lo = np.minimum(F, R)
                hi = np.maximum(F, R) + 1e-30
                S = (lo / hi) ** self.power if self.power != 1.0 else lo / hi
                masks.append(S.astype(F.dtype))
                self.kept += float(S.mean())
                self.k += 1
            pl.mask = masks

    def stats(self):
        return {'thabat_kept': self.kept / max(1, self.k)}

    def n_state(self):
        return int(sum(R.size for Rs in self.R for R in Rs))


class Mioni(Plugin):
    """Mind 241, Kamo no Yasunori (the channel that never learned what to ignore): a FrozenLook on the raw input;
    when it declares a change of the inputs, the hidden layers learn `boost` times faster for `window` examples."""
    KEY = 'LM0241.mioni'
    name = 'mioni'
    STAGE = 1

    def __init__(self, k=32, ratio=1.5, hold=20, boost=2.0, window=500, rate=0.001):
        self.k, self.ratio, self.hold = int(k), float(ratio), max(1, int(hold))
        self.boost, self.window, self.rate = float(boost), max(1, int(window)), float(rate)

    def init(self, L, rng):
        self.look = FrozenLook(k=self.k, rate=self.rate, ratio=self.ratio, hold=self.hold)
        self.seen, self.until, self.declared = 0, -1, 0

    def on_forward(self, L):
        if L.checking or L.x is None:
            return
        self.look.update(L.x)
        self.seen += 1
        if self.look.changed:
            self.declared += 1
            self.until = self.seen + self.window
            self.look.rebase()

    def on_grads(self, L):
        if L.checking or self.seen >= self.until or self.boost == 1.0:
            return
        b = self.boost
        for lay in L.layers:
            for n in lay.g:
                lay.g[n] *= b

    def stats(self):
        return {'mioni_declared': float(self.declared)}

    def n_state(self):
        return self.look.size() if hasattr(self, 'look') else 0


class Zad(Plugin):
    """Mind 260, Nasir Khusraw (value a study by the learning it buys, read by a sealed judge): every `every` learned
    examples, the loss on the example just learned is measured again after the step; rho = (loss before - loss after) /
    (lr m |g|^2) is averaged, and the step multiplier m <- clip(m exp(kappa (rho - target)), lo, hi)."""
    KEY = 'LM0260.zad'
    name = 'zad'
    STAGE = 99

    def __init__(self, every=4, target=0.7, kappa=0.05, lo=0.5, hi=2.0):
        self.every, self.target, self.kappa = max(1, int(every)), float(target), float(kappa)
        self.lo, self.hi = float(lo), float(hi)

    def init(self, L, rng):
        self.m, self.k, self.rho, self.gg, self.l0 = 1.0, 0, self.target, 0.0, 0.0
        self.m_mean = 1.0

    def lr_scale(self, L):
        if L.checking:
            return 1.0
        if (self.k + 1) % self.every == 0:
            gg = 0.0
            for o, n, mult in L.plist:
                g = o.g[n]
                gg += float(mult) * float(np.vdot(g, g))
            self.gg, self.l0 = gg, float(L.loss)
        return self.m

    def after_step(self, L):
        if L.checking:
            return
        self.k += 1
        if self.k % self.every or self.kappa == 0.0:
            return
        pred = float(L.stepper.lr) * self.m * float(getattr(L, 'scale', 1.0) or 0.0) / max(self.m, 1e-9) * self.gg
        if self.l0 < 0.05 or pred < 1e-6 or not math.isfinite(pred):
            return
        lg = L.predict_logits(L.x)
        e = np.exp(lg - lg.max())
        l1 = -math.log(float(e[int(L.y)] / e.sum()) + 1e-12)
        r = max(-2.0, min(2.0, (self.l0 - l1) / pred))
        self.rho += 0.05 * (r - self.rho)
        self.m = min(self.hi, max(self.lo, self.m * math.exp(self.kappa * (self.rho - self.target))))
        self.m_mean += 0.01 * (self.m - self.m_mean)

    def stats(self):
        return {'zad_m': float(self.m_mean), 'zad_rho': float(self.rho)}


class Hadiqa(Plugin):
    """Mind 282, Sanai of Ghazni (the verdict may not be taught by the fee): an example the learner got wrong while sure
    of itself (top probability above `conf`) on familiar inputs (no change of the inputs declared for `fam` examples) is
    after a relabelling nearly always a name that changed, not a feature that was wrong. Such an example teaches the
    read-out in full and the body only `wall` of it."""
    KEY = 'LM0282.hadiqa'
    name = 'hadiqa'
    STAGE = 1

    def __init__(self, conf=0.8, wall=0.5, fam=2000):
        self.conf, self.wall, self.fam = float(conf), float(wall), int(fam)

    def init(self, L, rng):
        self.n, self.walled = 0, 0
        if self.fam > 0:
            need_ctx(L, rng)

    def on_backward(self, L, li, da):
        if L.checking or li != len(L.layers) - 1:
            return da
        self.n += 1
        if self.fam > 0 and L.ctx.phase(L, 'input') < self.fam:
            return da                                # new inputs: an error here is about seeing, not naming
        p = L.probs
        if not L.correct and p is not None and float(p.max()) > self.conf:
            self.walled += 1
            return (da * self.wall).astype(da.dtype)
        return da

    def stats(self):
        return {'hadiqa_walled': float(self.walled) / max(1, self.n)}
