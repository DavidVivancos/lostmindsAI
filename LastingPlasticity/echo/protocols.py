# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Run a learner through a stream and measure it as the paper does.

    accuracy    average online accuracy: the share of examples predicted right before their label was used, over the
                whole run (the metric of the UPGD and FADE papers)
    late        the same over the last 30 % of the run
    bins        accuracy in slices of 25,000 examples
    test        (perm, perm60k) accuracy on 1,000 held-out MNIST test images after every task, without learning;
                `test_last10` over the last tenth of the run
    curve       accuracy by tenth of a task over the last fifth of the run
"""
import hashlib
import math
import time

import numpy as np

from .data import CHUNK, Stream

BIN = 25000


def run(learner, stream, steps, report_every=0, log=print):
    """Take a fresh learner through `steps` examples of a stream (a multiple of 2,500). Returns a dict of metrics, and
    a fingerprint: the sha1 of every loss and hit (equal fingerprints: identical runs)."""
    if steps % CHUNK:
        raise ValueError('steps must be a multiple of %d' % CHUNK)
    nb = int(math.ceil(steps / float(BIN)))
    bin_ok = np.zeros(nb, np.int64)
    bin_n = np.zeros(nb, np.int64)
    cv_ok = np.zeros((nb, 10), np.int64)
    cv_n = np.zeros((nb, 10), np.int64)
    t_ok = np.zeros(nb, np.int64)
    t_n = np.zeros(nb, np.int64)
    n_test = int(stream.p.get('test') or 0)
    block = stream.block
    ok = np.zeros(CHUNK, bool)
    ls = np.zeros(CHUNK, np.float64)
    h = hashlib.sha1()
    t0 = time.time()
    step = learner.step
    for c in range(steps // CHUNK):
        xs, ys, _ = stream.chunk(c)
        for i in range(CHUNK):
            ok[i], ls[i] = step(xs[i], int(ys[i]))
        h.update(ls.tobytes())
        h.update(ok.tobytes())
        start = c * CHUNK
        b = (start + np.arange(CHUNK)) // BIN
        np.add.at(bin_ok, b, ok)
        np.add.at(bin_n, b, 1)
        pos = (start + np.arange(CHUNK)) % block
        dec = np.minimum(9, pos * 10 // block)
        np.add.at(cv_ok, (b, dec), ok)
        np.add.at(cv_n, (b, dec), 1)
        done = (c + 1) * CHUNK
        if n_test and done % block == 0:
            xt, yt = stream.test_set(done // block - 1, n_test)
            hits = sum(int(np.argmax(learner.predict_logits(xt[i])) == yt[i]) for i in range(n_test))
            tb = (done - 1) // BIN
            t_ok[tb] += hits
            t_n[tb] += n_test
        if not np.isfinite(ls).all():
            raise FloatingPointError('loss not finite near example %d' % start)
        if report_every and done % report_every == 0:
            log('%9d examples  accuracy %.4f  %.0f examples/s' % (done, bin_ok.sum() / max(1, bin_n.sum()), done / (time.time() - t0)))
    kl = max(1, int(round(0.3 * nb)))
    k5 = max(1, nb // 5)
    out = {'steps': steps, 'accuracy': float(bin_ok.sum()) / bin_n.sum(),
           'late': float(bin_ok[nb - kl:].sum()) / bin_n[nb - kl:].sum(),
           'bins': [round(float(a) / n, 4) for a, n in zip(bin_ok, bin_n)],
           'curve': [round(float(a) / n, 4) if n else None for a, n in zip(cv_ok[nb - k5:].sum(0), cv_n[nb - k5:].sum(0))],
           'fingerprint': h.hexdigest()[:16], 'seconds': round(time.time() - t0, 1),
           'n_params': learner.n_params(), 'n_aux_params': learner.n_aux_params(), 'stats': learner.stats()}
    if t_n.sum():
        last = max(1, nb // 10)
        out['test'] = float(t_ok.sum()) / t_n.sum()
        out['test_last10'] = float(t_ok[nb - last:].sum()) / max(1, t_n[nb - last:].sum())
    return out


def run_protocol(build_fn, protocol, seed, steps, **kw):
    """build_fn(n_class, seed) -> learner; runs it on the protocol's stream with the same seed."""
    st = Stream(protocol, seed)
    return run(build_fn(st.n_class, seed), st, steps, **kw)
