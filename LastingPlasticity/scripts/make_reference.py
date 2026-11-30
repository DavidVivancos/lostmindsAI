#!/usr/bin/env python3
"""Write reference/reference.json: short runs of base15 and Echo on MNIST (seed 0), measured on the machine where
the package was checked bit-for-bit against the search's own engine. tests/test_reference.py compares against it."""
import json
import os
import platform
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from echo import Stream, build, run  # noqa: E402

np.seterr(all='ignore')
STEPS = 25000
out = {'steps': STEPS, 'machine': {'python': platform.python_version(), 'numpy': np.__version__,
                                   'cpu': platform.processor() or platform.machine()}, 'runs': {}}
for protocol in ('perm', 'label'):
    for gated in (False, True):
        st = Stream(protocol, 0)
        r = run(build(gated, n_class=st.n_class, seed=0), st, STEPS)
        key = '%s/%s/seed0' % ('echo' if gated else 'base15', protocol)
        out['runs'][key] = {'accuracy': r['accuracy'], 'fingerprint': r['fingerprint'], 'test': r.get('test'),
                            'open': {k: v for k, v in r['stats'].items() if k.startswith('open_')}}
        print(key, out['runs'][key])
os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reference'), exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reference', 'reference.json'), 'w') as f:
    json.dump(out, f, indent=1)
