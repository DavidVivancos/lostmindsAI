# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Tests on the real MNIST streams (skipped when MNIST is not in ./data or $ECHO_DATA; see echo/data.py).

    R1  the gates and mcore where they must leave the learner alone (25,000 examples): on input-permuted MNIST every
        switch of the pixels is detected by the context bus, so the couple learner's 'input' parts stay open and its
        'quiet' part closed and it is base15 bit for bit; on label-permuted MNIST the inputs never change, so mcore,
        the pair and transit never act and base16 and Echo are the couple learner bit for bit
    R2  the three variants reproduce the reference accuracies of reference/reference.json. The reference was measured
        on the machine where this package was checked bit for bit against the search's own engine (150,000 examples
        of perm and label). Floating-point results can differ between machines in the last digits, and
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
            for variant in ('base15', 'couple', 'base16', 'base17', 'echo'):
                st = Stream(protocol, 0)
                cls.res[(variant, protocol)] = run(build(variant, n_class=st.n_class, seed=0), st, cls.ref['steps'])

    def test_couple_is_base15_on_perm(self):
        a, b = self.res[('base15', 'perm')], self.res[('couple', 'perm')]
        self.assertEqual(a['fingerprint'], b['fingerprint'])
        self.assertEqual(b['stats']['open_sewc'], 1.0)
        self.assertEqual(b['stats']['open_recenter'], 1.0)
        self.assertEqual(b['stats']['open_hadiqa'], 0.0)

    def test_base17_and_base16_are_couple_on_label(self):
        a = self.res[('couple', 'label')]['fingerprint']
        self.assertEqual(a, self.res[('base16', 'label')]['fingerprint'])
        self.assertEqual(a, self.res[('base17', 'label')]['fingerprint'])
        self.assertEqual(self.res[('base17', 'label')]['stats']['mcore_held'], 0.0)
        self.assertEqual(self.res[('base17', 'label')]['stats'].get('open_univocal', 0.0), 0.0)

    def test_mcore_and_pair_act_on_perm(self):
        f = {v: self.res[(v, 'perm')]['fingerprint'] for v in ('couple', 'base16', 'base17', 'echo')}
        self.assertEqual(len(set(f.values())), 4)
        self.assertGreater(self.res[('base16', 'perm')]['stats']['mcore_held'], 0.3)
        self.assertGreater(self.res[('base17', 'perm')]['stats']['open_univocal'], 0.7)
        self.assertGreater(self.res[('echo', 'perm')]['stats']['open_univocal'], 0.7)
        self.assertEqual(self.res[('echo', 'perm')]['stats']['open_pool'], 0.0)

    def test_reference_accuracies(self):
        for (variant, protocol), r in self.res.items():
            key = '%s/%s/seed0' % (variant, protocol)
            want = self.ref['runs'][key]
            tol = 0.01 if protocol == 'perm' else 0.003
            self.assertAlmostEqual(r['accuracy'], want['accuracy'], delta=tol, msg=key)
            if r['fingerprint'] == want['fingerprint']:
                print('\n  %s: identical to the reference run, bit for bit' % key)


if __name__ == '__main__':
    unittest.main()
