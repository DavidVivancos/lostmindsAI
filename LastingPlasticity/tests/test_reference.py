"""Tests on the real MNIST streams (skipped when MNIST is not in ./data or $ECHO_DATA; see echo/data.py).

    R1  Echo and base15 are the same learner, bit for bit, on input-permuted MNIST: every switch of the pixels is
        detected by the context bus, so the 'input' parts stay open and the 'quiet' part closed (25,000 examples)
    R2  base15 and Echo reproduce the reference accuracies of reference/reference.json. The reference was measured on
        the machine where this package was checked bit for bit against the search's own engine (150,000 examples of
        perm and label, both learners). Floating-point results can differ between machines in the last digits, and
        on perm those differences grow, so the comparison has a tolerance; equal fingerprints are reported when found.
"""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers  # noqa: F401,E402  (puts the package on the path)
from echo import Stream, available, build, run  # noqa: E402

REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reference', 'reference.json')
HAVE = available('mnist', 'train') and available('mnist', 'test')


@unittest.skipUnless(HAVE, 'MNIST not found (see echo/data.py)')
class TestReference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(REF) as f:
            cls.ref = json.load(f)
        cls.res = {}
        for protocol in ('perm', 'label'):
            for gated in (False, True):
                st = Stream(protocol, 0)
                cls.res[(gated, protocol)] = run(build(gated, n_class=st.n_class, seed=0), st, cls.ref['steps'])

    def test_echo_is_base15_on_perm(self):
        a, b = self.res[(False, 'perm')], self.res[(True, 'perm')]
        self.assertEqual(a['fingerprint'], b['fingerprint'])
        self.assertEqual(b['stats']['open_sewc'], 1.0)
        self.assertEqual(b['stats']['open_recenter'], 1.0)
        self.assertEqual(b['stats']['open_hadiqa'], 0.0)

    def test_reference_accuracies(self):
        for (gated, protocol), r in self.res.items():
            key = '%s/%s/seed0' % ('echo' if gated else 'base15', protocol)
            want = self.ref['runs'][key]
            tol = 0.01 if protocol == 'perm' else 0.003
            self.assertAlmostEqual(r['accuracy'], want['accuracy'], delta=tol, msg=key)
            if r['fingerprint'] == want['fingerprint']:
                print('\n  %s: identical to the reference run, bit for bit' % key)


if __name__ == '__main__':
    unittest.main()
