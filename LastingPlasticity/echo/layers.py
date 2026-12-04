# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""The three hidden layers and the read-out of the learner. Each is the translation of one mind of the Encyclopedia of
Lost Minds into a learning component; the mind is named, and the plain technical role is given first.
"""
import math

import numpy as np

from .core import F32, Dense, Layer, WrapLayer, outer_into, sigmoid


class Standpoint(Dense):
    """Layer 1 - online per-input standardisation (mind 57, Protagoras: "man is the measure").

    The layer reads (x - m) / sqrt(v + floor), where m and v are running means of each input and of its squared
    deviation over about 1/rate examples; the first examples set the measure at once. A permutation of the pixels
    changes the reference with it. recenter(boost, settle) re-takes the measure `boost` times faster for `settle`
    examples (called by the Recenter part when the loss detector declares a change)."""
    KEY = 'LM0057.standpoint'

    def __init__(self, n_in, n_units, rng, dtype=F32, gain=2.0, rate=0.003, floor=0.01):
        Dense.__init__(self, n_in, n_units, rng, dtype=dtype, gain=gain)
        self.rate, self.floor = float(rate), float(floor)
        self.m = np.zeros(n_in, dtype)
        self.v = np.full(n_in, 1.0, dtype)
        self.boost_left, self.boost = 0, 1.0
        self.seen = 0

    def forward(self, a_prev, train=True):
        if train:
            r = self.rate * (self.boost if self.boost_left > 0 else 1.0)
            if self.seen < 1.0 / max(r, 1e-9):
                r = max(r, 1.0 / (self.seen + 1.0))              # the first examples set the measure at once
            self.seen += 1
            if self.boost_left > 0:
                self.boost_left -= 1
            d = a_prev - self.m
            self.m += (r * d).astype(self.dtype)
            self.v += (r * (d * d - self.v)).astype(self.dtype)
        self.sd = np.sqrt(self.v + self.floor).astype(self.dtype)
        return Dense.forward(self, ((a_prev - self.m) / self.sd).astype(self.dtype), train)

    def backward(self, da):
        return Dense.backward(self, da) / self.sd

    def recenter(self, boost, settle):
        self.boost, self.boost_left = float(boost), int(settle)

    def n_state(self):
        return int(2 * self.n_in)


class Governed(Layer):
    """Layer 2 - a fast pathway under a slow gate (mind 4, Ptahhotep: the governed neuron).

    a = sigmoid(h G + gb) * relu(h W + b). The gate has its own weights and learns `slow` times as fast as the
    pathway; a penalty lam * (gate - 1/2)^2 keeps the gates away from saturation."""
    KEY = 'LM0004.governed'
    in_mats = ('W', 'G')
    bias_for = {'W': 'b', 'G': 'gb'}

    def __init__(self, n_in, n_units, rng, dtype=F32, slow=0.1, lam=0.01, open_bias=1.0):
        self.n_in, self.n_units, self.n_out, self.dtype = n_in, n_units, n_units, dtype
        self.init_std = math.sqrt(2.0 / n_in)
        self.g_std = 0.1 * math.sqrt(1.0 / n_in)
        self.lam, self.open_bias = float(lam), float(open_bias)
        self.p = {'W': (rng.standard_normal((n_in, n_units)) * self.init_std).astype(dtype), 'b': np.zeros(n_units, dtype),
                  'G': (rng.standard_normal((n_in, n_units)) * self.g_std).astype(dtype), 'gb': np.full(n_units, open_bias, dtype)}
        self.roles = {'W': 'w', 'b': 'b', 'G': 'w', 'gb': 'b'}
        self.lr_mult = {'G': float(slow), 'gb': float(slow)}
        self._alloc_grads()
        self.unit_scale, self.train = None, True

    def forward(self, a_prev, train=True):
        self.a_prev, self.train = a_prev, train
        z = a_prev @ self.p['W'] + self.p['b']
        self.zpos = z > 0
        self.r = z * self.zpos
        self.s = sigmoid(a_prev @ self.p['G'] + self.p['gb'])
        self.a = self.s * self.r
        return self.a

    def backward(self, da):
        s, r = self.s, self.r
        dz = da * s * self.zpos
        du = (da * r + (2.0 * self.lam) * (s - 0.5)) * s * (1.0 - s)
        self.dz = dz
        down = self.p['W'] @ dz + self.p['G'] @ du
        if self.unit_scale is not None and self.train:
            dz = dz * self.unit_scale
        outer_into(self.a_prev, dz, self.g['W'])
        self.g['b'][:] = dz
        outer_into(self.a_prev, du, self.g['G'])
        self.g['gb'][:] = du
        return down

    def aux_loss(self):
        return self.lam * float(np.sum((self.s.astype(np.float64) - 0.5) ** 2))

    def reinit_unit(self, j, rng):
        self.p['W'][:, j] = (rng.standard_normal(self.n_in) * self.init_std).astype(self.dtype)
        self.p['G'][:, j] = (rng.standard_normal(self.n_in) * self.g_std).astype(self.dtype)
        self.p['b'][j] = 0
        self.p['gb'][j] = self.open_bias

    def stats(self):
        return {'gate_mean': float(self.s.mean())}


class Daimon(Layer):
    """Layer 3 - a soft choice among K learned re-framings of the units (mind 134, Apuleius: forms, a daemon, and the
    way back).

    h = relu(a W + b); pi = softmax(h R + r); out = (pi S) * h + pi T; the loss adds lam/2 (|pi S - 1|^2 + |pi T|^2),
    which holds every form near the unchanged state."""
    KEY = 'LM0134.daimon'
    in_mats = ('W',)
    bias_for = {'W': 'b'}

    def __init__(self, n_in, n_units, rng, dtype=F32, k=4, lam=0.1, spread=0.1):
        self.n_in, self.n_units, self.n_out, self.dtype = n_in, n_units, n_units, dtype
        self.K, self.lam = max(2, int(k)), float(lam)
        self.init_std = math.sqrt(2.0 / n_in)
        self.p = {'W': (rng.standard_normal((n_in, n_units)) * self.init_std).astype(dtype), 'b': np.zeros(n_units, dtype),
                  'S': (1.0 + float(spread) * rng.standard_normal((self.K, n_units))).astype(dtype),
                  'T': np.zeros((self.K, n_units), dtype),
                  'R': (rng.standard_normal((n_units, self.K)) * math.sqrt(1.0 / n_units)).astype(dtype),
                  'r': np.zeros(self.K, dtype)}
        self.roles = {'W': 'w', 'b': 'b', 'S': 'gain', 'T': 'b', 'R': 'gate', 'r': 'gate'}
        self._alloc_grads()
        self.unit_scale, self.train = None, True

    def forward(self, a_prev, train=True):
        self.a_prev, self.train = a_prev, train
        z = a_prev @ self.p['W'] + self.p['b']
        self.pos = z > 0
        h = (z * self.pos).astype(self.dtype)
        u = h @ self.p['R'] + self.p['r']
        e = np.exp(u - u.max())
        pi = (e / e.sum()).astype(self.dtype)
        sS, sT = pi @ self.p['S'], pi @ self.p['T']
        self.h, self.pi, self.sS, self.sT = h, pi, sS, sT
        self.a = (sS * h + sT).astype(self.dtype)
        return self.a

    def aux_loss(self):
        dS = (self.sS - 1.0).astype(np.float64)
        dT = self.sT.astype(np.float64)
        return 0.5 * self.lam * float(dS @ dS + dT @ dT)

    def backward(self, da):
        h, pi, sS, sT, lam = self.h, self.pi, self.sS, self.sT, self.lam
        gS = da * h + lam * (sS - 1.0)
        gT = da + lam * sT
        dpi = self.p['S'] @ gS + self.p['T'] @ gT
        du = (pi * (dpi - float(pi @ dpi))).astype(self.dtype)
        dh = da * sS + self.p['R'] @ du
        dz = (dh * self.pos).astype(self.dtype)
        self.dz = dz
        down = self.p['W'] @ dz
        if self.unit_scale is not None and self.train:
            dz = dz * self.unit_scale
        outer_into(self.a_prev, dz, self.g['W'])
        self.g['b'][:] = dz
        np.outer(pi, gS, out=self.g['S'])
        np.outer(pi, gT, out=self.g['T'])
        np.outer(h, du, out=self.g['R'])
        self.g['r'][:] = du
        return down

    def reinit_unit(self, j, rng):
        self.p['W'][:, j] = (rng.standard_normal(self.n_in) * self.init_std).astype(self.dtype)
        self.p['b'][j] = 0
        self.p['S'][:, j] = 1.0
        self.p['T'][:, j] = 0


class Samanvaya:
    """Read-out - three witnesses of one referent (mind 98, the Brahma Sutra: samanvaya, harmonisation).

    logits = sum_k g_k (h W_k + b_k), k in {quick, slow, inscribed}; g = softmax(h Q + q). The quick witness learns at
    `fast` times the step, the slow one at `slow` times; the inscribed one is a copy of the slow witness taken every
    `inscribe` learned examples and never trained. lam/2 |logits_quick - logits_slow|^2 keeps the two trained witnesses
    from drifting apart for no reason. stab > 0: the columns of the quick and slow witness are held to at most `stab`
    times their starting norm (a max-norm bound) and the grading logits to [-15, 15]."""
    KEY = 'LM0098.samanvaya'
    in_mats = ('Wq', 'Ws', 'Q')

    def __init__(self, n_in, n_class, rng, dtype=F32, fast=3.0, slow=0.3, inscribe=50000, lam=0.01, stab=0.0):
        self.n_in, self.n_class, self.dtype = n_in, n_class, dtype
        self.inscribe, self.lam = max(100, int(inscribe)), float(lam)
        self.stab = float(stab)
        self.n_bound = 0
        self.init_std = math.sqrt(1.0 / n_in)
        W = (rng.standard_normal((n_in, n_class)) * self.init_std).astype(dtype)
        self.p = {'Wq': W.copy(), 'bq': np.zeros(n_class, dtype), 'Ws': W.copy(), 'bs': np.zeros(n_class, dtype),
                  'Q': np.zeros((n_in, 3), dtype), 'q': np.array([0.0, 0.0, -2.0], dtype)}
        self.roles = {'Wq': 'w', 'bq': 'b', 'Ws': 'w', 'bs': 'b', 'Q': 'w', 'q': 'b'}
        self.bias_for = {'Wq': 'bq', 'Ws': 'bs', 'Q': 'q'}
        self.lr_mult = {'Wq': float(fast), 'bq': float(fast), 'Ws': float(slow), 'bs': float(slow)}
        self.g = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.Wa, self.ba = W.copy(), np.zeros(n_class, dtype)
        self.n = 0
        self.share = np.array([1 / 3, 1 / 3, 1 / 3])

    def forward(self, a, train=True):
        self.a_in = a
        u = a @ self.p['Q'] + self.p['q']
        if self.stab > 0.0:
            u = np.clip(u, -15.0, 15.0)
        e = np.exp(u - u.max())
        self.gk = e / e.sum()
        self.eq = a @ self.p['Wq'] + self.p['bq']
        self.es = a @ self.p['Ws'] + self.p['bs']
        self.ea = a @ self.Wa + self.ba
        g = self.gk
        return g[0] * self.eq + g[1] * self.es + g[2] * self.ea

    def aux_loss(self):
        d = (self.eq - self.es).astype(np.float64)
        return 0.5 * self.lam * float(d @ d)

    def backward(self, d):
        a, g = self.a_in, self.gk
        diff = self.lam * (self.eq - self.es)
        dq, ds = g[0] * d + diff, g[1] * d - diff
        outer_into(a, dq, self.g['Wq'])
        self.g['bq'][:] = dq
        outer_into(a, ds, self.g['Ws'])
        self.g['bs'][:] = ds
        dg = np.array([self.eq @ d, self.es @ d, self.ea @ d])
        du = (g * (dg - float(g @ dg))).astype(a.dtype)
        outer_into(a, du, self.g['Q'])
        self.g['q'][:] = du
        return self.p['Wq'] @ dq + self.p['Ws'] @ ds + self.Wa @ (g[2] * d) + self.p['Q'] @ du

    def observe(self, a, y, L):
        self.n += 1
        self.share += 0.001 * (self.gk - self.share)
        if self.stab > 0.0:
            cap = self.stab * self.init_std * math.sqrt(self.n_in)
            for k in ('Wq', 'Ws'):
                W = self.p[k]
                nrm = np.sqrt((W * W).sum(0))
                over = nrm > cap
                if over.any():
                    W[:, over] *= (cap / nrm[over]).astype(W.dtype)
                    self.n_bound += 1
        if self.n % self.inscribe == 0:
            self.Wa[:] = self.p['Ws']
            self.ba[:] = self.p['bs']

    def on_feature_reset(self, f):
        self.Wa[f] = 0

    def stats(self):
        return {'samanvaya_quick': float(self.share[0]), 'samanvaya_slow': float(self.share[1]),
                'samanvaya_inscribed': float(self.share[2])}

    def n_state(self):
        return int(self.Wa.size + self.ba.size)


class Transit(WrapLayer):
    """Mind 332, Ibn al-Nafis (blood reaches the other side of the heart only through the lungs, where it is exchanged
    against the ambient air): a wrap around a host layer (here LM0134.daimon) whose output is re-measured against a slow
    running ambient (mean and spread per feature) before it reaches the next stage, so that after a change of the inputs
    the read-out receives the new state on the scale it knows. `mix` keeps a share of the raw state. In Echo it is gated
    'input' without the stream's start: it acts only after a declared change of the inputs."""
    KEY = 'LM0332.transit'
    MIND = 332
    name = 'transit'

    def __init__(self, n_in, n_units, rng, dtype=F32, inner='dense', inner_kw=None, rate=0.002, eps=0.01, mix=1.0):
        self._wrap(n_in, n_units, rng, dtype, inner, inner_kw)
        self.rate, self.eps, self.mix = float(rate), float(eps), float(mix)
        self.mu = np.zeros(self.n_out)
        self.var = np.ones(self.n_out)
        self.k = 1.0 / np.sqrt(self.var + self.eps)

    def post(self, a, train):
        k = 1.0 / np.sqrt(self.var + self.eps)
        self.k = k
        out = self.mix * (a - self.mu) * k + (1.0 - self.mix) * a
        if train:                                    # the ambient is re-measured after its use (the gradient sees constants)
            d = a - self.mu
            self.mu += self.rate * d
            self.var += self.rate * (d * d - self.var)
        return out.astype(self.dtype)

    def post_back(self, d):
        return (d * (self.mix * self.k + (1.0 - self.mix))).astype(self.dtype)

    def stats(self):
        out = WrapLayer.stats(self)
        out['transit_spread'] = float(np.mean(np.sqrt(self.var)))
        return out

    def n_state(self):
        return WrapLayer.n_state(self) + int(self.mu.size + self.var.size + self.k.size)

