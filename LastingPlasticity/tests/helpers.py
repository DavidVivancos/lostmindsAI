# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Shared helpers for the tests: synthetic data (no download needed) and a finite-difference gradient check."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
np.seterr(all='ignore')

from echo import Stream, build_spec, echo_spec  # noqa: E402


def synthetic(n=6000, n_class=10, seed=0, noise=60.0, centre=False):
    """MNIST-shaped data: one random uint8 prototype per class, each example its prototype plus Gaussian noise. Pixels
    have class-specific means, so a permutation of the pixels is a real change of the inputs. centre=True keeps the
    ink inside the central 14 x 14 pixels and the border blank, as in MNIST, so that a permutation also moves ink to
    the border, which the context bus can see from the inputs alone."""
    g = np.random.default_rng(seed)
    protos = g.integers(0, 256, (n_class, 784)).astype(np.float64)
    protos *= (g.random((n_class, 784)) < 0.35)                # sparse, like handwriting
    if centre:
        mask = np.zeros((28, 28))
        mask[7:21, 7:21] = 1.0
        protos *= mask.reshape(-1)
    y = g.integers(0, n_class, n)
    X = protos[y] + noise * g.standard_normal((n, 784))
    if centre:
        X *= mask.reshape(-1)
    X = np.clip(X, 0, 255).astype(np.uint8)
    return X, y.astype(np.int64)


def stream(protocol='label', seed=0, n_class=10, **kw):
    X, y = synthetic(n_class=n_class, seed=100 + seed, **kw)
    return Stream(protocol, seed, X=X, y=y, n_class=n_class)


def losses(L, st, steps):
    out = np.zeros(steps)
    hits = np.zeros(steps, bool)
    for c in range(steps // 2500):
        xs, ys, _ = st.chunk(c)
        for i in range(2500):
            hits[c * 2500 + i], out[c * 2500 + i] = L.step(xs[i], int(ys[i]))
    return out, hits


def gradcheck(L, x, y, n_probe=20, seed=1):
    """Worst gap between the hand-written gradient and central differences of the trained loss, over every trained array
    (n_probe random entries and the entry with the largest gradient of each), and the entries compared. The gap is
    |num - g| / max(|num| + |g|, 1e-6): relative for ordinary entries, absolute (scaled by 1e-6) for the tiny ones,
    where a finite difference of a loss near 2 is dominated by rounding (one unit in the last place of the loss over
    2 eps is about 2e-11). The learner must be float64. It is left with checking=False."""
    L.freeze_consts(x, y)
    L.check_grads(x, y)
    grads = [(o, n, o.g[n].copy()) for o, n, mult in L.plist if mult != 0.0]
    rng = np.random.default_rng(seed)
    worst, count, per = 0.0, 0, {}
    for o, n, g in grads:
        flat, gf = o.p[n].reshape(-1), g.reshape(-1)
        cand = list(rng.integers(0, flat.size, n_probe)) + [int(np.argmax(np.abs(gf)))]
        w = 0.0
        for i in cand:
            old = flat[i]
            eps = 1e-5 * max(1.0, abs(old))
            flat[i] = old + eps
            lp = L.check_loss(x, y)
            flat[i] = old - eps
            lm = L.check_loss(x, y)
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            w = max(w, abs(num - gf[i]) / max(abs(num) + abs(gf[i]), 1e-6))
            count += 1
        per['%s.%s' % (type(o).__name__, n)] = w
        worst = max(worst, w)
    L.checking = False
    return worst, count, per


def float64_learner(variant, seed=0, n_class=10):
    return build_spec(echo_spec(variant), seed=seed, n_class=n_class, dtype=np.float64)
