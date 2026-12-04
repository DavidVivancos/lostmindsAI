# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""The learner's frame: one example at a time, predict first, then learn.

A learner is   hidden layers -> read-out,   a plain SGD step, and a list of parts. Parts see the learner at fixed
points of every step and may add gradients, scale the step, reset units, or skip the update. Everything is NumPy at
batch size 1 with hand-derived backward passes (checked against finite differences in tests/test_gradcheck.py).

Weight layout: a layer's matrix W has shape (n_in, n_units); z = a_prev @ W + b.
    incoming weights of unit j = W[:, j]          outgoing weights of feature f = next.W[f, :]

Hook points of a part (all optional), in the order they run inside Learner.step:
    before_step(L)               before the prediction
    on_forward(L)                after the prediction, before the backward pass
    skip(L) -> bool              True: this example is not learned from (no backward pass, no update)
    on_backward(L, l, da) -> da  just before hidden layer l is back-propagated; may add to dL/da_l
    on_grads(L)                  every gradient is ready; may add to or rescale them
    lr_scale(L) -> float         multiplies the step of this example
    after_step(L)                after the parameters moved
    on_unit_reset(L, l, j)       unit j of hidden layer l was re-initialised
    aux_loss(L), freeze(L)       value of an extra loss and its frozen constants (gradient check only)
Class attributes of a part: STAGE (hooks run in increasing STAGE, ties in the given order) and LOSS (True when
on_grads adds the exact gradient of aux_loss, so the gradient check includes it).

The learner is never told where a task begins. Parts that must know when the world changed read the context bus
(CtxBus), which detects changes of the inputs from the inputs alone.
"""
import math

import numpy as np

F32 = np.float32
GATE_W = 100000           # window of a gated part: examples since the last declared change of the inputs
NAMED_W = 250             # the opening of a naming before the bus has measured the spacing of two relabellings


# ----------------------------------------------------------------------------- small utilities
def flush_tiny(a, thr=1e-30):
    """Set numbers too small to matter to exactly zero (decaying traces otherwise drift into the slow denormal range)."""
    if a.dtype != F32:
        return
    m = np.abs(a) < thr
    if m.any():
        a[m] = 0


def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def outer_into(u, v, out):
    """out[i, j] = u[i] * v[j] without a temporary."""
    np.einsum('i,j->ij', u, v, out=out)
    return out


def sizes(arrs):
    return int(sum(a.size for a in arrs))


class SurpriseMeter:
    """A signal (usually the loss) followed on a fast and a slow time scale.
    z = (value - slow mean) / slow deviation;  gap = (fast mean - slow mean) / slow deviation."""

    def __init__(self, fast=0.05, slow=0.002, k=2.0, hold=30, warm=200):
        self.fast, self.slow, self.k, self.hold, self.warm = fast, slow, k, hold, warm
        self.mf = None
        self.ms = None
        self.dev = 0.5
        self.z = 0.0
        self.gap = 0.0
        self.run = 0
        self.sustained = False
        self.n = 0

    def update(self, v):
        if self.mf is None:
            self.mf = self.ms = v
            self.dev = abs(v) * 0.5 + 1e-3
        d = v - self.ms
        self.z = d / (self.dev + 1e-8)
        self.mf += self.fast * (v - self.mf)
        self.ms += self.slow * d
        self.dev += self.slow * (abs(d) - self.dev)
        self.gap = (self.mf - self.ms) / (self.dev + 1e-8)
        self.n += 1
        if self.n > self.warm and self.gap > self.k:
            self.run += 1
        else:
            self.run = 0
        self.sustained = self.run >= self.hold
        return self.z


class DropMeter:
    """A fast and a slow running accuracy; a drop is declared when the fast one stays `delta` below the slow one for
    `hold` steps in a row (after `warm` steps). rebase() accepts the present level."""

    def __init__(self, fast=0.05, slow=0.002, delta=0.2, hold=5, warm=500):
        self.fast, self.slow, self.delta, self.hold, self.warm = float(fast), float(slow), float(delta), int(hold), int(warm)
        self.af, self.as_, self.run, self.n, self.sustained = 0.0, 0.0, 0, 0, False

    def update(self, correct):
        v = 1.0 if correct else 0.0
        self.n += 1
        if self.n == 1:
            self.af = self.as_ = v
        self.af += self.fast * (v - self.af)
        self.as_ += self.slow * (v - self.as_)
        self.run = self.run + 1 if (self.n > self.warm and self.as_ - self.af > self.delta) else 0
        self.sustained = self.run >= self.hold
        return self.as_ - self.af

    def rebase(self):
        self.as_ = self.af
        self.run, self.sustained = 0, False


class FrozenLook:
    """An untrained perceptual channel kept frozen on purpose (mind 241, Kamo no Yasunori). A slow running picture of
    normal input (per-input mean and variance) is read through a fixed random projection that never learns; the size of
    the projected deviation is the input's novelty. `changed` is True once its fast mean has stayed above `ratio` times
    its slow mean for `hold` steps (after `warm` steps). It sees the inputs only, never the loss, so it fires on a new
    pixel permutation and stays quiet when only the class names change."""
    KEY = 'LM0241.look'

    def __init__(self, k=32, rate=0.001, fast=0.02, slow=0.0005, ratio=1.5, hold=20, warm=2000, seed=241):
        self.k, self.rate, self.fast, self.slow = int(k), float(rate), float(fast), float(slow)
        self.ratio, self.hold, self.warm, self.seed = float(ratio), int(hold), int(warm), int(seed)
        self.R = self.mu = self.var = None
        self.nf = self.ns = 0.0
        self.run, self.n, self.changed = 0, 0, False

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.R is None:
            d = x.shape[0]
            self.R = (np.random.default_rng(self.seed).standard_normal((d, self.k)) / math.sqrt(d)).astype(np.float64)
            self.mu, self.var = x.copy(), np.full(d, 0.05)
        z = ((x - self.mu) / np.sqrt(self.var + 1e-3)) @ self.R
        v = float(z @ z) / self.k
        self.n += 1
        if self.n == 1:
            self.nf = self.ns = v
        self.nf += self.fast * (v - self.nf)
        self.ns += self.slow * (v - self.ns)
        dx = x - self.mu
        self.mu += self.rate * dx
        self.var += self.rate * (dx * dx - self.var)
        self.run = self.run + 1 if (self.n > self.warm and self.nf > self.ratio * self.ns) else 0
        self.changed = self.run >= self.hold
        return v

    def rebase(self):
        self.ns = self.nf
        self.run, self.changed = 0, False

    def size(self):
        return 0 if self.R is None else int(self.R.size + self.mu.size + self.var.size)


# ----------------------------------------------------------------------------- parts
class Plugin:
    """Base class of every part (see the hook points at the top of this file)."""
    STAGE = 1
    LOSS = False
    name = 'plugin'

    def n_state(self):
        return 0


class CtxBus(Plugin):
    """The context bus: what changed and when, in stream time.
        input_t    stream time of the last declared change of the inputs (a FrozenLook on the raw input)
        relabel_t  stream time of the last declared relabelling: the learner's own accuracy dropped (DropMeter) and no
                   change of the inputs was declared within `veto` examples before it or `wait` examples after it
    Created on first request (need_ctx), so a learner without a part that reads it is unchanged."""
    KEY = 'NAS.ctxbus'
    name = 'ctx'
    STAGE = -5

    def __init__(self, k=32, ratio=1.5, hold=20, drop=0.2, wait=40, veto=300):
        self.k, self.ratio, self.hold, self.drop = int(k), float(ratio), max(1, int(hold)), float(drop)
        self.wait, self.veto = max(1, int(wait)), max(1, int(veto))

    def init(self, L, rng):
        if getattr(self, '_ready', False):
            return
        self._ready = True
        self.look = FrozenLook(k=self.k, rate=0.001, ratio=self.ratio, hold=self.hold, seed=15)
        self.meter = DropMeter(delta=self.drop, hold=5, warm=500)
        self.input_t = self.relabel_t = self.last_t = -10 ** 9
        self.kind, self.pend = None, None
        self.n_input = self.n_relabel = 0
        self.detections, self.relabels = [], []
        L.ctx = self

    def _now(self, L):
        return int(L.__dict__.get('stream_t', L.t))

    def before_step(self, L):
        if L.checking or L.x is None or L.__dict__.get('_depth', 1) > 1:
            return                                   # a part stepping again on the same example: not a new example
        self.look.update(L.x)
        if self.look.changed:
            self.look.rebase()
            t = self._now(L)
            self.input_t = self.last_t = t
            self.kind, self.pend = 'input', None
            self.n_input += 1
            self.detections.append(t)
            if len(self.detections) > 2000:
                self.detections = self.detections[-2000:]

    def on_forward(self, L):
        if L.checking or L.__dict__.get('_depth', 1) > 1:
            return
        t = self._now(L)
        self.meter.update(L.correct)
        if self.meter.sustained:
            self.meter.rebase()
            if t - self.input_t > self.veto and self.pend is None:
                self.pend = t
        if self.pend is not None and t - self.pend >= self.wait:
            if t - self.input_t > self.veto + self.wait:
                self.relabel_t = self.last_t = self.pend
                self.kind = 'relabel'
                self.n_relabel += 1
                self.relabels.append(self.pend)
                if len(self.relabels) > 2000:
                    self.relabels = self.relabels[-2000:]
            self.pend = None

    def spacing_r(self):
        """The median spacing of the last eight declared relabellings, None before two are known."""
        key = len(self.relabels)
        if self.__dict__.get('_spr_key') != key:
            ts = [int(x) for x in self.relabels[-9:]]
            d = [b - a for a, b in zip(ts[:-1], ts[1:]) if b > a]
            self._spr_key, self._spr = key, (float(np.median(d[-8:])) if d else None)
        return self._spr

    def renaming(self, L, permille=100):
        """Is the learner inside the opening of a naming: a drop of its accuracy waiting for confirmation, or a declared
        relabelling less than `permille` of the measured relabel spacing ago (NAMED_W examples before two are known)?"""
        if self.__dict__.get('pend') is not None:
            return True
        sp = self.spacing_r()
        win = max(1.0, permille * sp / 1000.0) if sp else float(NAMED_W)
        return (self._now(L) - int(self.relabel_t)) < win

    def phase(self, L, kind=None):
        """Examples since the last change (of `kind`: 'input' or 'relabel'); a large number when none."""
        t = self._now(L)
        last = self.last_t if kind is None else (self.input_t if kind == 'input' else self.relabel_t)
        return t - last

    def stats(self):
        return {'ctx_input': float(self.n_input), 'ctx_relabel': float(self.n_relabel)}

    def n_state(self):
        return self.look.size() if hasattr(self, 'look') else 0


def need_ctx(L, rng=None):
    """The learner's context bus, created and joined to the parts on first use."""
    bus = L.__dict__.get('ctx')
    if bus is not None:
        return bus
    for pl in L.plugins:
        if isinstance(pl, CtxBus):
            pl.init(L, rng)
            return pl
    bus = CtxBus()
    bus.init(L, rng)
    L.plugins.append(bus)                            # Learner.__init__ re-sorts the parts and their hooks after init
    if '_h_pre' in L.__dict__:
        L._hooks()
    return bus


class Gate:
    """A part seen through a gate (mind 328, al-Tusi's couple: a component introduced for one effect produces all its
    effects, and the unwanted ones are cancelled by machinery of their own). Kind 'input': the part acts only while the
    context bus has declared a change of the inputs within the last `w` examples (the start of the stream counts as
    one). Kind 'quiet': it acts only otherwise. Closed, every hook is skipped and the hooks that return something hand
    back what they were given, so a closed part is exactly the learner without it."""
    KEY = 'LM0328.couple'

    KINDS = ('input', 'quiet', 'named', 'renamed')

    def __init__(self, pl):
        self.pl = pl
        self.kind, self.w = pl._when[0], pl._when[1]
        self.start = bool(pl._when[2]) if len(pl._when) > 2 else True

    def is_open(self, L):
        if L.checking:
            return True                  # a gradient check sees every part
        bus = L.__dict__.get('ctx')
        if bus is None:
            return self.kind == 'input' and self.start
        t = int(L.__dict__.get('stream_t', L.t))
        last = max(int(bus.input_t), 0) if self.start else int(bus.input_t)
        if self.kind in ('named', 'renamed'):
            # the plateau of a naming (day 20): never where the inputs change (as 'quiet'), and not in the opening of a
            # relabelling, from a drop of the accuracy (pending) to `w` per mille of the measured relabel spacing after it.
            # 'renamed' is that opening. A naming needs a declared relabelling first: on perm these gates stay shut.
            if (t - last) < GATE_W or int(bus.relabel_t) < 0:
                o = False
            else:
                inside = bus.renaming(L, self.w if 0 < self.w <= 1000 else 100)
                o = inside if self.kind == 'renamed' else not inside
        else:
            fresh = (t - last) < self.w
            o = fresh if self.kind == 'input' else not fresh
        pl = self.pl
        pl._gate_n = pl.__dict__.get('_gate_n', 0) + 1
        if o:
            pl._gate_open = pl.__dict__.get('_gate_open', 0) + 1
        return o

    def before_step(self, L):
        if self.is_open(L):
            self.pl.before_step(L)

    def on_forward(self, L):
        if self.is_open(L):
            self.pl.on_forward(L)

    def on_grads(self, L):
        if self.is_open(L):
            self.pl.on_grads(L)

    def after_step(self, L):
        if self.is_open(L):
            self.pl.after_step(L)

    def skip(self, L):
        return bool(self.pl.skip(L)) if self.is_open(L) else False

    def on_backward(self, L, li, da):
        return self.pl.on_backward(L, li, da) if self.is_open(L) else da

    def lr_scale(self, L):
        return self.pl.lr_scale(L) if self.is_open(L) else 1.0

    def on_unit_reset(self, L, l, j):
        self.pl.on_unit_reset(L, l, j)     # bookkeeping always reaches the part


def gate_of(pl):
    return Gate(pl) if pl.__dict__.get('_when') else pl


# ----------------------------------------------------------------------------- layers
class Layer:
    """Interface of a hidden layer.
    p / g      : parameters and their gradients (dicts of arrays of equal shapes)
    roles      : name -> 'w' (weight matrix), 'b' (bias), 'gain', 'gate'
    in_mats    : parameter names whose ROWS are indexed by the features of the layer below
    bias_for   : weight name -> bias name (used for the bias correction when a unit below is reset)
    lr_mult    : name -> multiplier of the step for that array"""
    in_mats = ('W',)
    bias_for = {'W': 'b'}
    unit_scale = None
    lr_mult = {}

    def _alloc_grads(self):
        self.g = {k: np.zeros_like(v) for k, v in self.p.items()}

    def feat_of_unit(self, j):
        return (j,)

    def unit_feats(self):
        f = self.__dict__.get('_ufeats')
        if f is None:
            f = self._ufeats = np.array([self.feat_of_unit(j) for j in range(self.n_units)], dtype=np.int64)
        return f

    def unit_activity(self):
        return np.abs(self.a)

    def set_scale(self, owner, arr):
        """Several mechanisms may each scale a unit's share of the update; the layer applies their product."""
        d = self.__dict__.setdefault('_scales', {})
        if arr is None:
            d.pop(owner, None)
        else:
            d[owner] = arr
        s = None
        for v in d.values():
            s = v if s is None else s * v
        self.unit_scale = s


class Dense(Layer):
    """z = a_prev W + b ; a = relu(z)."""

    def __init__(self, n_in, n_units, rng, dtype=F32, gain=2.0):
        self.n_in, self.n_units, self.dtype = n_in, n_units, dtype
        self.init_std = math.sqrt(gain / n_in)
        self.p = {'W': (rng.standard_normal((n_in, n_units)) * self.init_std).astype(dtype),
                  'b': np.zeros(n_units, dtype)}
        self.roles = {'W': 'w', 'b': 'b'}
        self._alloc_grads()
        self.unit_scale = None      # optional per-unit multiplier on this layer's own gradient (not on what flows down)
        self.train = True
        self.n_out = n_units
        self.a = None

    def forward(self, a_prev, train=True):
        self.a_prev, self.train = a_prev, train
        z = a_prev @ self.p['W'] + self.p['b']
        self.z = z
        self.pos = z > 0
        self.a = z * self.pos
        return self.a

    def backward(self, da):
        dz = da * self.pos
        self.dz = dz
        down = self.p['W'] @ dz
        if self.unit_scale is not None and self.train:
            dz = dz * self.unit_scale
        outer_into(self.a_prev, dz, self.g['W'])
        self.g['b'][:] = dz
        return down

    def reinit_unit(self, j, rng):
        self.p['W'][:, j] = (rng.standard_normal(self.n_in) * self.init_std).astype(self.dtype)
        self.p['b'][j] = 0


class WrapLayer(Layer):
    """A host layer with a mind's step after it (the search's day 12; gated as a part from day 18): forward =
    post(inner.forward(a)), backward = inner.backward(post_back(da)). The inner layer's arrays keep their names and are
    shared, not copied, so every part that acts on a layer's arrays by name sees them as before. A wrap may be gated
    like a part (al-Tusi's couple, LM0328.couple): closed, it is the inner layer alone and its own arrays are not taught.
    Ported from the search engine (nasday-019, core.WrapLayer) without its warm-start adoption."""

    def _wrap(self, n_in, n_units, rng, dtype, inner, inner_kw):
        from .model import LAYERS
        self.inner = LAYERS[inner](n_in, n_units, rng, dtype=dtype, **dict(inner_kw or {}))
        self.n_in, self.n_units, self.n_out, self.dtype = n_in, self.inner.n_units, self.inner.n_out, dtype
        self.in_mats = tuple(self.inner.in_mats)
        self.bias_for = dict(getattr(self.inner, 'bias_for', {}))
        self.p, self.g = dict(self.inner.p), dict(self.inner.g)
        self.roles = dict(getattr(self.inner, 'roles', {}))
        self.lr_mult = dict(getattr(self.inner, 'lr_mult', {}))
        self._inner_keys = tuple(self.inner.p)
        self.train, self.a = True, None

    def add(self, name, arr, role):
        if name in self.__dict__.get('_inner_keys', ()):
            self._alias_inner(name)
        self.p[name] = arr
        self.g[name] = np.zeros_like(arr)
        self.roles[name] = role

    def _alias_inner(self, name):
        """A wrap's own array with the name of one of its inner layer's: the inner one is seen as 'i.<name>'."""
        al = 'i.' + name
        self.__dict__.setdefault('_alias', {})[al] = name
        self.p[al], self.g[al] = self.inner.p[name], self.inner.g[name]
        self.roles[al] = self.roles.pop(name, 'w')
        if name in self.lr_mult:
            self.lr_mult[al] = self.lr_mult.pop(name)
        self.bias_for = {(al if k == name else k): (al if v == name else v) for k, v in self.bias_for.items()}
        self.in_mats = tuple(al if k == name else k for k in self.in_mats)
        self._inner_keys = tuple(al if k == name else k for k in self._inner_keys)

    def _iname(self, k):
        return self.__dict__.get('_alias', {}).get(k, k)

    @property
    def unit_scale(self):
        return self.inner.unit_scale

    @unit_scale.setter
    def unit_scale(self, v):
        if 'inner' in self.__dict__:
            self.inner.unit_scale = v

    def set_scale(self, owner, arr):
        self.inner.set_scale(owner, arr)

    def post(self, a, train):
        return a

    def post_back(self, d):
        return d

    def forward(self, a_prev, train=True):
        self.a_prev, self.train = a_prev, train
        if self.__dict__.get('_closed'):             # gated and closed: the host's layer alone
            self._skip = True
            self.a = self.inner.forward(a_prev, train)
            return self.a
        self._skip = False
        self.a = self.post(self.inner.forward(a_prev, train), train)
        return self.a

    def backward(self, da):
        if self.__dict__.get('_skip'):
            for k in self.g:                         # closed: the wrap's own arrays are not taught
                if k not in self._inner_keys:
                    self.g[k][...] = 0
            down = self.inner.backward(da)
        else:
            down = self.inner.backward(self.post_back(da))
        self.dz = getattr(self.inner, 'dz', None)
        return down

    def feat_of_unit(self, j):
        return self.inner.feat_of_unit(j)

    def reinit_unit(self, j, rng):
        self.inner.reinit_unit(j, rng)

    def unit_activity(self):
        return self.inner.unit_activity()

    def unit_params(self, j):
        if hasattr(self.inner, 'unit_params'):
            back = {v: k for k, v in self.__dict__.get('_alias', {}).items()}
            return [(back.get(n, n), ix) for n, ix in self.inner.unit_params(j)]
        out = []
        for name in self._inner_keys:
            arr = self.inner.p[self._iname(name)]
            if arr.ndim == 2 and arr.shape[1] == self.inner.n_units:
                out.append((name, (slice(None), j)))
            elif arr.ndim == 1 and arr.shape[0] == self.inner.n_units:
                out.append((name, j))
        return out

    def on_feature_reset(self, f):
        if hasattr(self.inner, 'on_feature_reset'):
            self.inner.on_feature_reset(f)

    def aux_loss(self):
        return float(self.inner.aux_loss()) if hasattr(self.inner, 'aux_loss') else 0.0

    def freeze(self, L):
        if hasattr(self.inner, 'freeze'):
            self.inner.freeze(L)

    def stats(self):
        return dict(self.inner.stats()) if hasattr(self.inner, 'stats') else {}

    def n_state(self):
        return int(self.inner.n_state()) if hasattr(self.inner, 'n_state') else 0

    def recenter(self, boost, settle):
        if hasattr(self.inner, 'recenter'):
            self.inner.recenter(boost, settle)


class SGD:
    """w -= lr * scale * lr_mult * g for every trained array."""
    name = 'sgd'

    def __init__(self, lr=0.01):
        self.lr = float(lr)

    def init(self, L):
        pass

    def apply(self, L, scale):
        s = self.lr * scale
        for obj, name, mult in L.plist:
            obj.p[name] -= (s * mult) * obj.g[name]

    def on_unit_reset(self, L, l, j):
        pass

    def n_state(self):
        return 0


# ----------------------------------------------------------------------------- the learner
class Learner:
    """Hidden layers + read-out + SGD + parts. step(x, y) predicts, then learns from the label."""

    def __init__(self, layers, head, stepper, plugins, rng, dtype=F32):
        self.layers, self.head, self.stepper = layers, head, stepper
        self.plugins = sorted(plugins, key=lambda p: getattr(p, 'STAGE', 1))     # stable: ties keep the given order
        self.rng, self.dtype = rng, dtype
        self.t = 0
        self.loss = 0.0
        self.correct = False
        self.checking = False
        self.x = None
        self.y = 0
        self.probs = None
        self.scale = 1.0
        self.resets = 0
        self.rested = 0
        self._own = bool(getattr(head, 'OWN_LOSS', False))      # the read-out trains on a loss of its own (needs the label)
        self._rebuild_plist()
        gated = [pl for pl in self.plugins if pl.__dict__.get('_when')]
        if gated or any(lay.__dict__.get('_when') for lay in self.layers) or head.__dict__.get('_when'):
            need_ctx(self, rng)          # a gated part or layer reads the bus (created before any part draws from rng)
        for k, pl in enumerate(list(self.plugins)):
            if hasattr(pl, 'init'):
                # a gated part draws its own numbers, so that a part that never opens leaves the learner's random
                # stream - and so the learner - exactly as it was without it
                pl.init(self, np.random.default_rng([17, k, 1 + len(gated)]) if pl.__dict__.get('_when') else rng)
        self._rebuild_plist()            # parts may own trained arrays (objects with .p and .g)
        self.stepper.init(self)
        self._hooks()

    def _rebuild_plist(self):
        """The list the stepper walks: (object, parameter name, learning-rate multiplier)."""
        self.plist = []
        for obj in list(self.layers) + [self.head] + [pl for pl in self.plugins if hasattr(pl, 'p') and hasattr(pl, 'g')]:
            for name in obj.p:
                self.plist.append((obj, name, float(getattr(obj, 'lr_mult', {}).get(name, 1.0))))
        self._pidx = {(id(o), n): i for i, (o, n, _) in enumerate(self.plist)}

    def _hooks(self):
        self.plugins = sorted(self.plugins, key=lambda p: getattr(p, 'STAGE', 1))
        P = self.plugins
        G = [gate_of(pl) for pl in P]

        def H(name):
            return [g for g, pl in zip(G, P) if hasattr(pl, name)]
        self._h_pre = H('before_step')
        self._h_fwd = H('on_forward')
        self._h_skip = H('skip')
        self._h_bwd = H('on_backward')
        self._h_grads = H('on_grads')
        self._h_scale = H('lr_scale')
        self._h_after = H('after_step')
        self._h_reset = H('on_unit_reset')
        # gated wrap layers (a layer mind behind al-Tusi's gate): opened or closed once per example, before it
        self._gl = [lay for lay in self.layers if lay.__dict__.get('_when')]
        if self.head.__dict__.get('_when'):
            self._gl = self._gl + [self.head]          # a gated read-out mind (Echo's pool behind 'named'), the same way
        for lay in self._gl:
            if not isinstance(lay.__dict__.get('_gate'), Gate):
                lay._gate = Gate(lay)

    def pindex(self, obj, name):
        """Position of a parameter in plist (None when it is not trained)."""
        return self._pidx.get((id(obj), name))

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop('_pidx', None)
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault('_own', bool(getattr(self.head, 'OWN_LOSS', False)))
        self._pidx = {(id(o), n): i for i, (o, n, _) in enumerate(self.plist)}

    def unit_slices(self, l, j):
        """Every trained array entry tied to unit j of hidden layer l, as (plist position, numpy index)."""
        lay, nxt = self.layers[l], self.next_of(l)
        out = []
        for name, arr in lay.p.items():
            i = self.pindex(lay, name)
            if i is None:
                continue
            if arr.ndim == 2 and arr.shape[1] == lay.n_units:
                out.append((i, (slice(None), j)))
            elif arr.ndim == 1 and arr.shape[0] == lay.n_units:
                out.append((i, j))
        for name in nxt.in_mats:
            i = self.pindex(nxt, name)
            if i is not None:
                for f in lay.feat_of_unit(j):
                    out.append((i, f))
        return out

    def weights(self, hidden_only=False):
        """(object, name) of every weight matrix (role 'w')."""
        objs = list(self.layers) + ([] if hidden_only else [self.head])
        return [(o, n) for o in objs for n in o.p if o.roles.get(n) == 'w']

    def next_of(self, l):
        return self.layers[l + 1] if l + 1 < len(self.layers) else self.head

    def reset_unit(self, l, j, bias_fix=None):
        """Re-initialise unit j of hidden layer l: fresh incoming weights, zero outgoing weights. bias_fix: the unit's
        mean activation, moved into the next layer's bias before the outgoing weights are zeroed."""
        lay, nxt = self.layers[l], self.next_of(l)
        for k, f in enumerate(lay.feat_of_unit(j)):
            for name in nxt.in_mats:
                if bias_fix is not None and name in getattr(nxt, 'bias_for', {}):
                    nxt.p[nxt.bias_for[name]] += float(bias_fix[k]) * nxt.p[name][f]
                nxt.p[name][f] = 0
            if hasattr(nxt, 'on_feature_reset'):
                nxt.on_feature_reset(f)
        lay.reinit_unit(j, self.rng)
        self.stepper.on_unit_reset(self, l, j)
        for pl in self._h_reset:
            pl.on_unit_reset(self, l, j)
        self.resets += 1

    # ---- one training step (prequential: predict first, then learn)
    def step(self, x, y):
        """Returns (correct, loss) of the prediction made before the label was used. stream_t counts the examples of
        the stream; a part that steps the learner again on the same example (deliberation) does not advance it."""
        d = self.__dict__.get('_depth', 0)
        if d == 0:
            self.stream_t = self.__dict__.get('stream_t', 0) + 1
        self._depth = d + 1
        try:
            return self._step(x, y)
        finally:
            self._depth = d

    def _step(self, x, y):
        self.x, self.y = x, y
        for pl in self._h_pre:
            pl.before_step(self)
        for lay in self._gl:
            lay._closed = not lay._gate.is_open(self)
        a = x = self.x
        for lay in self.layers:
            a = lay.forward(a, True)
        logits = self.head.forward(a, True)
        lmx = logits.max()
        e = np.exp(logits - lmx)
        p = e / e.sum()
        self.probs = p
        hp = getattr(self.head, 'host_probs', None)      # the host path's own confidence (pool read-out), else p
        self.conf_probs = p if hp is None else hp
        self.correct = bool(int(np.argmax(logits)) == y)
        self.loss = float(-math.log(float(p[y]) + 1e-12))
        for pl in self._h_fwd:
            pl.on_forward(self)
        if self._h_skip:
            for pl in self._h_skip:
                if pl.skip(self):
                    self.scale = 0.0
                    self.rested += 1             # t counts the examples learned from, so "every n steps" is never skipped
                    return self.correct, self.loss
        d = p.copy()
        d[y] -= 1.0
        self.dlogits = d
        if self._own:
            self.head.y = y
        da = self.head.backward(d)
        for li in range(len(self.layers) - 1, -1, -1):
            for pl in self._h_bwd:
                da = pl.on_backward(self, li, da)
            da = self.layers[li].backward(da)
        for pl in self._h_grads:
            pl.on_grads(self)
        scale = 1.0
        for pl in self._h_scale:
            scale *= pl.lr_scale(self)
        self.scale = scale
        if scale > 0.0:
            self.stepper.apply(self, scale)
        self.head.observe(a, y, self)
        for pl in self._h_after:
            pl.after_step(self)
        self.t += 1
        if self.t & 127 == 0:
            self.flush()
        return self.correct, self.loss

    def flush(self):
        """Every 128 learned examples: zero the numbers that have decayed below 1e-30."""
        for obj, name, _ in self.plist:
            flush_tiny(obj.p[name])
        for o in [self.stepper, self.head] + list(self.layers) + list(self.plugins):
            f = getattr(o, 'tiny', None)
            if f is not None:
                for a in f():
                    flush_tiny(a)

    # ---- without side effects
    def predict_logits(self, x):
        a = x
        for lay in self.layers:
            a = lay.forward(a, False)
        return self.head.forward(a, False)

    # ---- gradient check support: total loss and its gradient at a fixed state
    def check_loss(self, x, y):
        """Cross-entropy plus every auxiliary loss, with no state change. Call freeze_consts() once before."""
        self.x, self.y = x, y
        lg = self.predict_logits(x)
        p = softmax(lg)
        self.probs = p
        self.loss = -math.log(float(p[y]) + 1e-300)
        total = self.head.loss_value(y) if self._own else self.loss      # the pool's own loss (split 2)
        for obj in list(self.layers) + [self.head]:
            if hasattr(obj, 'aux_loss'):
                total += obj.aux_loss()
        for pl in self.plugins:
            if hasattr(pl, 'aux_loss'):
                total += pl.aux_loss(self)
        return total

    def check_grads(self, x, y):
        """Forward + backward with every loss-gradient hook; parameters and part state do not change."""
        self.checking = True
        self.x, self.y = x, y
        lg = self.predict_logits(x)
        p = softmax(lg)
        self.probs = p
        self.loss = -math.log(float(p[y]) + 1e-300)
        d = p.copy()
        d[y] -= 1.0
        self.dlogits = d
        if self._own:
            self.head.y = y
        da = self.head.backward(d)
        for li in range(len(self.layers) - 1, -1, -1):
            for pl in self._h_bwd:
                da = pl.on_backward(self, li, da)
            da = self.layers[li].backward(da)
        for pl in self._h_grads:
            if getattr(pl.__dict__.get('pl', pl), 'LOSS', False):
                pl.on_grads(self)

    def freeze_consts(self, x, y):
        """Let layers, read-out and parts capture what they treat as constants (stop-gradient targets)."""
        self.checking = True
        self.x, self.y = x, y
        for lay in self._gl:
            lay._closed = not lay._gate.is_open(self)    # a check sees gated layers and read-outs open, as parts
        lg = self.predict_logits(x)
        self.probs = softmax(lg)
        for obj in list(self.layers) + [self.head] + list(self.plugins):
            if hasattr(obj, 'freeze'):
                obj.freeze(self)

    # ---- accounting
    def n_params(self):
        """Trained numbers that take part in prediction (auxiliary read-outs of parts are counted apart)."""
        return int(sum(obj.p[name].size for obj, name, _ in self.plist if not getattr(obj, 'AUX_PARAMS', False)))

    def n_aux_params(self):
        """Trained numbers of the parts' own auxiliary read-outs, which never enter a prediction."""
        return int(sum(obj.p[name].size for obj, name, _ in self.plist if getattr(obj, 'AUX_PARAMS', False)))

    def n_state(self):
        n = self.stepper.n_state()
        for obj in list(self.layers) + [self.head] + list(self.plugins):
            if hasattr(obj, 'n_state'):
                n += int(obj.n_state())
        return int(n)

    def stats(self):
        out = {}
        for obj in list(self.layers) + [self.head] + list(self.plugins):
            if hasattr(obj, 'stats'):
                for k, v in obj.stats().items():
                    out[k] = round(float(v), 5)
        for pl in list(self.plugins) + list(self._gl):     # how often each gated part or layer was open
            n = pl.__dict__.get('_gate_n', 0)
            if n:
                out['open_%s' % getattr(pl, 'name', type(pl).__name__)] = round(pl.__dict__.get('_gate_open', 0) / float(n), 5)
        return out

    def finite(self):
        return all(np.isfinite(obj.p[name]).all() for obj, name, _ in self.plist)
