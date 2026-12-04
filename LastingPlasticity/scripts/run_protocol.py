#!/usr/bin/env python3
# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Run Echo (or one of the learners it grew from) on one of the paper's protocols and print the measurements.

    python scripts/run_protocol.py --protocol elabel --seed 0 --steps 5000000          # FADE's horizon
    python scripts/run_protocol.py --protocol perm --seed 0 --steps 10000000 --variant base15
    python scripts/run_protocol.py --protocol label --steps 100000 --json out.json

Data: see echo/data.py (MNIST and EMNIST balanced, the original IDX files, in ./data or $ECHO_DATA).
Time: one example takes about 1 ms on one core, so 10 M examples take about 3 hours; one process per core.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from echo import PROTOCOLS, Stream, build, run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--protocol', choices=sorted(PROTOCOLS), default='label')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=100000, help='a multiple of 2,500')
    ap.add_argument('--variant', choices=('echo', 'base17', 'base16', 'couple', 'base15'), default='echo',
                    help='echo: the final learner (base18); base17: without the named read-out, canon and univocal 0.5; '
                         'base16: without the pair and transit too; couple: without mcore; base15: without the couple')
    ap.add_argument('--every', type=int, default=100000, help='print progress every so many examples (0: never)')
    ap.add_argument('--json', default=None, help='also write the result here')
    a = ap.parse_args(argv)
    np.seterr(all='ignore')
    st = Stream(a.protocol, a.seed)
    L = build(a.variant, n_class=st.n_class, seed=a.seed)
    print('%s on %s, seed %d, %d examples: %d parameters (+%d auxiliary)' % (
        a.variant, a.protocol, a.seed, a.steps, L.n_params(), L.n_aux_params()))
    res = run(L, st, a.steps, report_every=a.every)
    res.update(learner=a.variant, protocol=a.protocol, seed=a.seed)
    print('average online accuracy %.5f   late (last 30 %%) %.5f' % (res['accuracy'], res['late']))
    if 'test' in res:
        print('held-out test after each task %.5f   last tenth %.5f' % (res['test'], res['test_last10']))
    print('fingerprint %s   %.0f s' % (res['fingerprint'], res['seconds']))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
