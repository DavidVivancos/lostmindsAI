# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""The read-out of Echo (base18): samanvaya pooled with Ibn Taymiyya's mihakk behind the named gate.

PoolHead (found by the search on day 13; the bounded share follows Stephen I's regnum, mind 254) pools the host's
read-out and a mind's read-out as distributions, the mind holding at most smax of the vote; with split=2 each path learns
from its own cross-entropy and only the share learns from the pooled loss, so the host learns exactly as without the mind.
Behind a closed gate the pool is the host alone. Mihakk (mind 351) reads each class by the agreement of the present state
with the reliability-weighted direction of a few retained, audited particulars. Code copied from the search engine of
nasday-020 (nas/core.py DuoHead, PoolHead; nas/minds/mind_0351_ibn_taymiyya.py), without its warm-start tool (adopt).
"""
import math

import numpy as np

from .core import F32


class DuoHead:
    """Day 12: a read-out mind as a second path beside the host's read-out, not in its place.
    On day 11 every read-out mind replaced samanvaya in its host form and lost about 0.011 on the score for the slot
    alone (nas011report.md section 4), so the mind's own idea was never seen inside the host. Here
        logits = A(a) + gmix * B(a)
    where A is the host's read-out (as it is in the host), B is the mind's read-out, and gmix is one learned number
    starting at `g0` (ReZero-style, Bachlechner et al. 2021: the sum starts as the host and the second path is opened
    by the gradient d(loss)/d(gmix) = <dlogits, B(a)>). B's arrays carry the prefix 'm.' so the parts that act on
    read-out arrays by name (l2 on the head, sewc where=head) see both, and A keeps its own names.
    Parameters: those of A and B and one more. A head with a loss of its own (OWN_LOSS) cannot be B."""

    def __init__(self, n_in, n_class, rng, dtype=F32, host='linear', host_kw=None, mind='linear', mind_kw=None, g0=0.1):
        from .model import HEADS
        HA, HB = HEADS[host], HEADS[mind]
        if getattr(HB, 'OWN_LOSS', False) or getattr(HA, 'OWN_LOSS', False):
            raise ValueError('a read-out with a loss of its own cannot be one path of a duo read-out')
        self.n_in, self.n_class, self.dtype = n_in, n_class, dtype
        self.A = HA(n_in, n_class, rng, dtype=dtype, **dict(host_kw or {}))
        self.B = HB(n_in, n_class, rng, dtype=dtype, **dict(mind_kw or {}))
        self.WANTS_X = bool(getattr(self.A, 'WANTS_X', False) or getattr(self.B, 'WANTS_X', False))
        self.p, self.g, self.roles, self.lr_mult, self.bias_for = {}, {}, {}, {}, {}
        for pre, h in (('', self.A), ('m.', self.B)):
            for k in h.p:
                self.p[pre + k], self.g[pre + k] = h.p[k], h.g[k]
                self.roles[pre + k] = getattr(h, 'roles', {}).get(k, 'w')
                if k in getattr(h, 'lr_mult', {}):
                    self.lr_mult[pre + k] = h.lr_mult[k]
            for k, v in getattr(h, 'bias_for', {}).items():
                self.bias_for[pre + k] = pre + v
        self.in_mats = tuple(self.A.in_mats) + tuple('m.' + k for k in self.B.in_mats)
        self.p['gmix'] = np.array([float(g0)], dtype)
        self.g['gmix'] = np.zeros(1, dtype)
        self.roles['gmix'] = 'gain'
        self.share = 0.0

    def forward(self, a, train=True):
        if self.WANTS_X:
            for h in (self.A, self.B):
                if getattr(h, 'WANTS_X', False):
                    h.x = self.x
        self.la = self.A.forward(a, train)
        self.lb = self.B.forward(a, train)
        return self.la + self.p['gmix'][0] * self.lb

    def backward(self, d):
        gm = self.p['gmix'][0]
        self.g['gmix'][0] = float(d @ self.lb)
        da = self.A.backward(d)
        return da + self.B.backward((gm * d).astype(d.dtype))

    def observe(self, a, y, L):
        self.A.observe(a, y, L)
        self.B.observe(a, y, L)
        self.share += 0.001 * (abs(float(self.p['gmix'][0])) * float(np.abs(self.lb).mean()) /
                               (float(np.abs(self.la).mean()) + 1e-9) - self.share)

    def on_feature_reset(self, f):
        for h in (self.A, self.B):
            if hasattr(h, 'on_feature_reset'):
                h.on_feature_reset(f)

    def aux_loss(self):
        hs = (self.A,) if self.__dict__.get('_closed') else (self.A, self.B)   # day 18: a closed pool's mind adds nothing
        return float(sum(h.aux_loss() for h in hs if hasattr(h, 'aux_loss')))

    def freeze(self, L):
        for h in (self.A, self.B):
            if hasattr(h, 'freeze'):
                h.freeze(L)

    def reinit(self, rng):
        self.A.reinit(rng)
        self.B.reinit(rng)

    def stats(self):
        out = {'duo_gmix': float(self.p['gmix'][0]), 'duo_share': float(self.share)}
        for pre, h in (('', self.A), ('m.', self.B)):
            if hasattr(h, 'stats'):
                try:
                    out.update({pre + k: v for k, v in h.stats().items()})
                except Exception:
                    pass
        return out

    def n_state(self):
        return int(sum(int(h.n_state()) for h in (self.A, self.B) if hasattr(h, 'n_state')))

    def __getattr__(self, name):
        # attributes a part reads on the read-out (E, F, share, ...) come from the host's read-out
        if name in ('A', 'B') or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.__dict__['A'], name)


class PoolHead(DuoHead):
    KEY = 'NAS.pool'
    name = 'pool'
    """NAS.pool - Day 13 (Stephen I's regnum, mind 254): a read-out mind beside the host's read-out with a bounded share.
    The day-12 duo summed logits, A + gmix * B, with nothing to stop gmix: it grew from 0.1 to 1-10 in five of six
    read-out minds, the second path's logits came to 2-50 times the host's, confidence rose, the rest-when-sure rule
    rested more and the learner learned less (nas012report.md sections 5-6; nas012compare.md). Here the two paths are
    pooled as distributions, each under a hard limit:
        p = (1 - s) softmax(A(a)) + s softmax(B(a)),     s = smax * sigmoid(u)
    so the mind can never hold more than `smax` of the vote, however sure it is; s starts at `s0`. The output is log p
    (the learner's softmax of it is p itself). The host path's own probabilities are published as host_probs: the
    rest-when-sure rule reads them (Learner.conf_probs), not the pooled ones. Parameters: those of A and B and u."""

    def __init__(self, n_in, n_class, rng, dtype=F32, host='linear', host_kw=None, mind='linear', mind_kw=None,
                 smax=0.3, s0=0.05, split=0, lam_b=1.0, body_b=None):
        DuoHead.__init__(self, n_in, n_class, rng, dtype=dtype, host=host, host_kw=host_kw, mind=mind, mind_kw=mind_kw,
                         g0=0.0)
        # day 16 (the gate of 27 Nov): pooled as distributions, the loss -log p_y saturates where the host is sure and
        # wrong - p_y never falls below s/C - so after a relabelling the host path gets a fraction of its gradient (a
        # useless second path cost the plain learner label 0.772 -> 0.561 at 20 k). split=1: each path is also trained
        # on its own cross-entropy, loss = -log p_y - log pa_y - lam_b log pb_y (the host's read-out then takes about
        # twice its step). split=2: each path is trained on its own cross-entropy alone - the host's read-out learns
        # exactly as it would without the mind - and only the share s learns from the pooled -log p_y (the two
        # distributions held as constants there, as in the gradient check through freeze). body_b: whether the mind
        # path's gradient reaches the features (1) or not (0: the host learns exactly as without the mind - the default
        # with split 2; in base15 a council read-out teaching the body cost EMNIST 0.089 at 20 k).
        self.split, self.lam_b = int(split), float(lam_b)
        self.body_b = (0.0 if self.split == 2 else 1.0) if body_b is None else (1.0 if float(body_b) > 0.5 else 0.0)
        if self.split:
            self.OWN_LOSS = True
        del self.p['gmix'], self.g['gmix'], self.roles['gmix']
        self.smax = float(min(max(smax, 1e-3), 0.95))
        q = min(max(float(s0) / self.smax, 1e-4), 1.0 - 1e-4)
        self.p['pmix'] = np.array([math.log(q / (1.0 - q))], dtype)
        self.g['pmix'] = np.zeros(1, dtype)
        self.roles['pmix'] = 'gain'
        self.s_mean = float(s0)
        self.host_probs = None

    def _s(self):
        return self.smax / (1.0 + math.exp(-float(self.p['pmix'][0])))

    def forward(self, a, train=True):
        if self.WANTS_X:
            for h in (self.A, self.B):
                if getattr(h, 'WANTS_X', False):
                    h.x = self.x
        self.a_in = a
        self.la = self.A.forward(a, train)
        ea = np.exp(self.la - self.la.max())
        if self.__dict__.get('_closed'):
            # day 18: a gated read-out mind (head_kw when: input|quiet) behind a closed gate: the host's read-out alone,
            # the mind's path neither asked nor taught (with split 2 the host learns exactly as without the mind)
            self.pa = ea / ea.sum()
            self.pb, self.abst, self.s = self.pa, True, 0.0
            self.pp = self.pa
            self.host_probs = self.pa
            return np.log(np.maximum(self.pp, 1e-30)).astype(self.dtype)
        self.lb = self.B.forward(a, train)
        eb = np.exp(self.lb - self.lb.max())
        self.pa, self.pb = ea / ea.sum(), eb / eb.sum()
        # day 16: a mind path may abstain on an example (Innocent III's court when no case matches): the vote is then
        # the host's alone and the share is not moved by it
        self.abst = bool(getattr(self.B, 'abstain', False))
        self.s = s = 0.0 if self.abst else self._s()
        self.pp = (1.0 - s) * self.pa + s * self.pb
        self.host_probs = self.pa
        return np.log(np.maximum(self.pp, 1e-30)).astype(self.dtype)

    def backward(self, d):
        s = self.s
        g = d.astype(np.float64) / np.maximum(self.pp, 1e-30)            # d(loss)/dp, from d(loss)/d(log p)
        da = (1.0 - s) * self.pa * (g - float(self.pa @ g))
        db = s * self.pb * (g - float(self.pb @ g))
        sp = self.__dict__.get('split')
        if sp:
            y = int(self.y)
            if sp == 2:
                da, db = self.pa.copy(), self.lam_b * self.pb
            else:
                da = da + self.pa
                db = db + self.lam_b * self.pb
            da[y] -= 1.0
            db[y] -= self.lam_b
        sig = s / self.smax
        self.g['pmix'][0] = 0.0 if self.__dict__.get('abst') else float(g @ (self.pb - self.pa)) * self.smax * sig * (1.0 - sig)
        out = self.A.backward(da.astype(self.dtype))
        if self.__dict__.get('_closed'):
            for k in self.B.g:                       # day 18: closed, the mind's path is not taught
                self.B.g[k][...] = 0
            return out
        vb = self.B.backward(db.astype(self.dtype))
        if self.__dict__.get('body_b', 1.0):
            out = out + vb
        return out

    def observe(self, a, y, L):
        self.A.observe(a, y, L)
        if self.__dict__.get('_closed'):
            return
        self.B.observe(a, y, L)
        self.s_mean += 0.001 * (self.s - self.s_mean)

    def freeze(self, L):
        DuoHead.freeze(self, L)
        self.fpa, self.fpb = np.array(self.pa, copy=True), np.array(self.pb, copy=True)
        self.fa = np.array(self.a_in, copy=True)

    def loss_value(self, y):
        """Day 16 (split): the trained loss at the present forward pass, for the gradient check."""
        y = int(y)
        if self.__dict__.get('_closed'):              # day 18: closed, the host's own cross-entropy alone
            v = -math.log(float(self.pa[y]) + 1e-300)
            return 2.0 * v if self.split == 1 else (v - math.log(float(self.fpa[y]) + 1e-300) if self.split == 2 else v)
        if self.split == 2:
            s = self.s
            pp = (1.0 - s) * self.fpa + s * self.fpb               # the paths' distributions held as constants
            v = -math.log(float(pp[y]) + 1e-300) - math.log(float(self.pa[y]) + 1e-300)
        else:
            v = -math.log(float(self.pp[y]) + 1e-300) - math.log(float(self.pa[y]) + 1e-300)
        if self.lam_b:
            pb = self.pb
            if not self.body_b:                   # the mind path's loss seen through the frozen features
                lb = np.asarray(self.B.forward(self.fa, False), np.float64)
                eb = np.exp(lb - lb.max())
                pb = eb / eb.sum()
            v -= self.lam_b * math.log(float(pb[y]) + 1e-300)
        return v                                  # (the paths' own aux losses are added by check_loss)

    def stats(self):
        out = {'pool_s': float(self._s()), 'pool_s_mean': float(self.s_mean)}
        for pre, h in (('', self.A), ('m.', self.B)):
            if hasattr(h, 'stats'):
                try:
                    out.update({pre + k: v for k, v in h.stats().items()})
                except Exception:
                    pass
        return out


class Mihakk:
    """LM0351.mihakk (Ibn Taymiyya: universals assembled from retained particulars, weighed by their reliability).
    logits_c = s * cover_c * cos(a, u_c) + c_c;  u_c = sum_k r_ck d_ck (unit directions of retained particulars)."""
    KEY = 'LM0351.mihakk'
    name = 'mihakk'
    in_mats = ()
    bias_for = {}
    lr_mult = {}

    def __init__(self, n_in, n_class, rng, dtype=F32, k=6, audit=0.05, s0=5.0, seed=351):
        self.n_in, self.n_class, self.dtype = n_in, n_class, dtype
        self.k, self.audit = max(1, int(k)), float(audit)
        self.p = {'s': np.array([float(s0)], dtype), 'c': np.zeros(n_class, dtype)}
        self.g = {k_: np.zeros_like(v) for k_, v in self.p.items()}
        self.roles = {'s': 'gain', 'c': 'b'}
        self.D = np.zeros((n_class, self.k, n_in))
        self.r = np.zeros((n_class, self.k))
        self.cos_u = None

    def _universals(self):
        U = np.einsum('ck,ckn->cn', self.r, self.D)
        nrm = np.linalg.norm(U, axis=1)
        return U / np.maximum(nrm, 1e-9)[:, None], np.minimum(1.0, self.r.sum(axis=1) / self.k)

    def forward(self, a, train=True):
        self.a_in = np.asarray(a, np.float64)
        self.na = float(np.linalg.norm(self.a_in)) + 1e-9
        self.U, self.cov = self._universals()
        self.cs = self.U @ self.a_in / self.na
        s = float(self.p['s'][0])
        return (s * self.cov * self.cs + self.p['c']).astype(self.dtype)

    def backward(self, d):
        d = np.asarray(d, np.float64)
        s = float(self.p['s'][0])
        w = d * self.cov
        self.g['s'][0] = float(w @ self.cs)
        self.g['c'][...] = d
        da = s * ((w @ self.U) / self.na - float(w @ self.cs) * self.a_in / (self.na * self.na))
        return da.astype(self.dtype)

    def observe(self, a, y, L):
        y = int(y)
        a = np.asarray(a, np.float64)
        n = float(np.linalg.norm(a))
        if n < 1e-9 or y >= self.n_class:
            return
        d = a / n
        agree = np.maximum(self.D[y] @ d, 0.0)                 # the audit: witnesses that agree with this testimony
        self.r[y] += self.audit * (agree - self.r[y])
        j = int(np.argmin(self.r[y]))
        if self.r[y, j] < 0.5:                                 # the least reliable witness gives way to the new particular
            self.D[y, j] = d
            self.r[y, j] = 0.5

    def reinit(self, rng):
        self.p['c'][:] = 0
        self.D[:] = 0.0
        self.r[:] = 0.0

    def on_feature_reset(self, f):
        self.D[:, :, f] = 0.0

    def stats(self):
        return {'mihakk_cover': float(np.mean(np.minimum(1.0, self.r.sum(axis=1) / self.k))),
                'mihakk_scale': float(self.p['s'][0])}

    def n_state(self):
        return int(self.D.size + self.r.size)
