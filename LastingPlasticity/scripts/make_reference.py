#!/usr/bin/env python3
# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Write reference/reference.json: short runs of the five variants on MNIST (seed 0), measured on the machine where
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
    for variant in ('base15', 'couple', 'base16', 'base17', 'echo'):
        st = Stream(protocol, 0)
        r = run(build(variant, n_class=st.n_class, seed=0), st, STEPS)
        key = '%s/%s/seed0' % (variant, protocol)
        out['runs'][key] = {'accuracy': r['accuracy'], 'fingerprint': r['fingerprint'], 'test': r.get('test'),
                            'open': {k: v for k, v in r['stats'].items() if k.startswith('open_')},
                            'mcore_held': r['stats'].get('mcore_held')}
        print(key, out['runs'][key])
os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reference'), exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reference', 'reference.json'), 'w') as f:
    json.dump(out, f, indent=1)
