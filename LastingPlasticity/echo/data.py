# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Data sets and the four streaming protocols of the paper.

Every stream is a pure function of (protocol, seed, chunk index), so a run can be re-created at any point. One example
per step; the learner predicts first and then receives the label; no task labels and no boundaries are given.

    perm      input-permuted MNIST: a new random pixel permutation every 5,000 examples (never returns); after each
              task, a held-out test on 1,000 MNIST test images under that task's permutation, without learning
    label     label-permuted MNIST: the ten labels re-permuted every 2,500 examples; inputs unchanged
    elabel    label-permuted EMNIST balanced (47 classes), re-permuted every 2,500 examples
    perm60k   input-permuted MNIST with 60,000 examples per task, plus the held-out test after each task

Examples are drawn uniformly with replacement from the training set. Pixels are scaled to [0, 1].

Data files (looked for in $ECHO_DATA, then ./data): either the original gzipped IDX files
    train-images-idx3-ubyte.gz  train-labels-idx1-ubyte.gz  t10k-images-idx3-ubyte.gz  t10k-labels-idx1-ubyte.gz
    emnist-balanced-train-images-idx3-ubyte.gz  emnist-balanced-train-labels-idx1-ubyte.gz
(optionally inside sub-folders mnist/ and emnist/, or EMNIST's gzip.zip from NIST), or mnist_train.npz /
mnist_test.npz with arrays X (N, 784) uint8 and y.
"""
import gzip
import os
import zipfile

import numpy as np

CHUNK = 2500
N_IN = 784

PROTOCOLS = {
    'perm': dict(rid=1, block=5000, data='mnist', kind='perm', test=1000),
    'label': dict(rid=2, block=2500, data='mnist', kind='label'),
    'elabel': dict(rid=13, block=2500, data='emnist', kind='label'),
    'perm60k': dict(rid=12, block=60000, data='mnist', kind='perm', test=1000),
}
PERM_TAG = {'perm': 101, 'perm60k': 131}
LABEL_TAG = {'label': 102, 'elabel': 132}
SETS = {'mnist': dict(n_class=10, prefix={'train': 'train', 'test': 't10k'}),
        'emnist': dict(n_class=47, prefix={'train': 'emnist-balanced-train', 'test': 'emnist-balanced-test'})}
_CACHE = {}


def data_dirs():
    out = []
    if os.environ.get('ECHO_DATA'):
        out.append(os.environ['ECHO_DATA'])
    out.append(os.path.join(os.getcwd(), 'data'))
    out.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
    return out


def _idx(raw):
    """An IDX file of unsigned bytes as a uint8 array."""
    if raw[:2] != b'\x00\x00' or raw[2] != 8:
        raise RuntimeError('not an idx file of unsigned bytes')
    nd = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], 'big') for i in range(nd)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * nd).reshape(dims)


def _orient(name, X):
    X = X.reshape(X.shape[0], 28, 28)
    if name == 'emnist':
        X = X.transpose(0, 2, 1)            # EMNIST stores each image transposed
    return np.ascontiguousarray(X.reshape(X.shape[0], 784))


def _from_zip(zpath, base):
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.replace('\\', '/').split('/')[-1] == base:
                return gzip.decompress(z.read(n))
    return None


def _find(name, split):
    pre = SETS[name]['prefix'][split]
    img, lab = '%s-images-idx3-ubyte.gz' % pre, '%s-labels-idx1-ubyte.gz' % pre
    for d in data_dirs():
        npz = os.path.join(d, '%s_%s.npz' % (name, split))
        if os.path.exists(npz):
            z = np.load(npz)
            return np.ascontiguousarray(z['X']).reshape(len(z['y']), -1), z['y'].astype(np.int64)
        for sub in (os.path.join(d, name), d):
            pi, pl = os.path.join(sub, img), os.path.join(sub, lab)
            if os.path.exists(pi) and os.path.exists(pl):
                with gzip.open(pi, 'rb') as f:
                    X = _idx(f.read())
                with gzip.open(pl, 'rb') as f:
                    y = _idx(f.read())
                return _orient(name, X), y.astype(np.int64)
        if name == 'emnist':
            for zp in (os.path.join(d, 'gzip.zip'), os.path.join(d, 'emnist', 'gzip.zip')):
                if os.path.exists(zp):
                    ri, rl = _from_zip(zp, img), _from_zip(zp, lab)
                    if ri is not None and rl is not None:
                        return _orient(name, _idx(ri)), _idx(rl).astype(np.int64)
    return None


def load(name='mnist', split='train'):
    """X uint8 (N, 784), y int64 (N,)."""
    key = (name, split)
    if key not in _CACHE:
        got = _find(name, split)
        if got is None:
            raise FileNotFoundError('data set %s/%s not found in %s (see echo/data.py)' % (name, split, ', '.join(data_dirs())))
        X, y = got
        if X.shape[1] != N_IN or X.shape[0] != y.shape[0] or X.dtype != np.uint8:
            raise RuntimeError('%s/%s has an unexpected shape %s' % (name, split, X.shape))
        _CACHE[key] = (X, y)
    return _CACHE[key]


def available(name='mnist', split='train'):
    try:
        load(name, split)
        return True
    except (FileNotFoundError, RuntimeError):
        return False


def _rng(*key):
    return np.random.default_rng([int(k) for k in key])


def n_class_of(protocol):
    return SETS[PROTOCOLS[protocol]['data']]['n_class']


class Stream:
    """A seekable stream: chunk(c) returns the steps [c*CHUNK, (c+1)*CHUNK) as float32 inputs and int64 labels.
    X, y may be given directly (e.g. synthetic data for tests); otherwise the protocol's data set is loaded."""

    def __init__(self, protocol, seed, X=None, y=None, Xt=None, yt=None, n_class=None):
        self.p = PROTOCOLS[protocol]
        self.protocol = protocol
        self.seed = int(seed)
        self.block = self.p['block']
        if X is None:
            X, y = load(self.p['data'], 'train')
        self.X, self.y = X, y
        self.n_class = int(n_class) if n_class else SETS[self.p['data']]['n_class']
        self.Xt, self.yt = Xt, yt
        self._memo = {}

    def _perm(self, s):
        key = s
        if key not in self._memo:
            if len(self._memo) > 64:
                self._memo.clear()
            self._memo[key] = _rng(self.seed, PERM_TAG[self.protocol], s).permutation(N_IN)
        return self._memo[key]

    def _lperm(self, s):
        return _rng(self.seed, LABEL_TAG[self.protocol], s).permutation(self.n_class)

    def chunk(self, c):
        t0 = c * CHUNK
        s = t0 // self.block
        g = _rng(self.seed, self.p['rid'], c)
        idx = g.integers(0, self.X.shape[0], CHUNK)
        xb = self.X[idx]
        yb = self.y[idx].copy()
        if self.p['kind'] == 'perm':
            xb = xb[:, self._perm(s)]
        else:
            yb = self._lperm(s)[yb]
        x = xb.astype(np.float32)
        x *= np.float32(1.0 / 255.0)
        return x, yb, s

    def test_set(self, s, n=1000):
        """n held-out test images (a fresh random choice per task) under the permutation of task s, and labels."""
        if self.Xt is None:
            self.Xt, self.yt = load(self.p['data'], 'test')
        g = _rng(self.seed, 141, s)
        idx = g.choice(self.Xt.shape[0], n, replace=False)
        x = self.Xt[idx][:, self._perm(s)].astype(np.float32)
        x *= np.float32(1.0 / 255.0)
        return x, self.yt[idx]
