"""Correctness tests that need no data download (synthetic MNIST-shaped streams).

    C1  gradient check of every trained array, at initialisation and after training steps, for base15 and Echo
    C2  determinism (same seed, same run) and finiteness
    C3  learning: a label-permuted stream is learned far above chance
    C4  shuffled-label control: with labels independent of the inputs, accuracy stays at chance
    C5  mutants: a sign-flipped update, a zero step and one zeroed gradient are each caught by C1 or C3
    C6  the gate (al-Tusi's couple): a closed part is exactly the learner without it, an open part exactly the
        ungated part; a negative control with a short window must differ
    C7  unit keywords: every unit of the learner has one unique keyword (LMnnnn.name, STD.name or NAS.name) that
        matches its mind number, and the registry resolves it
Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import float64_learner, gradcheck, losses, stream
from echo import build, build_spec, echo_spec
from echo.core import SGD

TOL = 1e-4          # relative gap allowed between analytic and numerical gradients (float64, central differences)


def warm(L, st, n):
    xs, ys, _ = st.chunk(0)
    for i in range(n):
        L.step(xs[i].astype(np.float64), int(ys[i]))
    return xs[n].astype(np.float64), int(ys[n])


class TestGradients(unittest.TestCase):
    """C1: the backward pass of every layer, the read-out and every loss part agrees with finite differences."""

    def _check(self, gated, n_warm):
        L = float64_learner(gated)
        x, y = warm(L, stream('label'), n_warm)
        worst, count, per = gradcheck(L, x, y)
        n_arrays = sum(1 for _, _, m in L.plist if m != 0.0)
        self.assertEqual(len(per), n_arrays)                  # every trained array was checked
        self.assertGreater(count, 20 * n_arrays // 2)
        self.assertLess(worst, TOL, 'worst relative gap %.2e: %s' % (worst, {k: v for k, v in per.items() if v > TOL}))

    def test_base15_at_init(self):
        self._check(False, 0)

    def test_base15_after_training(self):
        self._check(False, 120)

    def test_echo_after_training(self):
        self._check(True, 120)


class TestDeterminism(unittest.TestCase):
    """C2."""

    def test_same_seed_same_run(self):
        a, _ = losses(build(True, seed=3), stream('label', 3), 5000)
        b, _ = losses(build(True, seed=3), stream('label', 3), 5000)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.isfinite(a).all())

    def test_other_seed_other_run(self):
        a, _ = losses(build(True, seed=3), stream('label', 3), 2500)
        b, _ = losses(build(True, seed=4), stream('label', 3), 2500)
        self.assertFalse(np.array_equal(a, b))

    def test_parameter_count(self):
        self.assertEqual(build(True, n_class=10).n_params(), 98397)
        self.assertEqual(build(True, n_class=47).n_params(), 105131)
        self.assertEqual(build(False, n_class=10).n_params(), 98397)


class TestLearning(unittest.TestCase):
    """C3 and C4: it learns where there is something to learn, and only there."""

    def test_learns_label_permuted_stream(self):
        L = build(True, seed=0)
        _, hits = losses(L, stream('label', 0), 15000)
        late = hits[-5000:].mean()
        self.assertGreater(late, 0.6, 'late online accuracy %.3f' % late)
        self.assertTrue(L.finite())

    def test_shuffled_labels_stay_at_chance(self):
        st = stream('label', 0)
        st.y = np.random.default_rng(9).integers(0, 10, st.y.shape[0])     # labels independent of the inputs
        _, hits = losses(build(True, seed=0), st, 10000)
        self.assertLess(hits[-5000:].mean(), 0.15)


class SignFlippedSGD(SGD):
    def apply(self, L, scale):
        s = self.lr * scale
        for obj, name, mult in L.plist:
            obj.p[name] += (s * mult) * obj.g[name]


class TestMutants(unittest.TestCase):
    """C5: each learning-breaking mutant is caught."""

    def _late(self, L):
        _, hits = losses(L, stream('label', 0), 10000)
        return hits[-5000:].mean()

    def test_sign_flipped_update_is_caught(self):
        L = build(True, seed=0)
        L.stepper.__class__ = SignFlippedSGD
        self.assertLess(self._late(L), 0.3)

    def test_zero_step_is_caught(self):
        L = build(True, seed=0)
        L.stepper.lr = 0.0
        self.assertLess(self._late(L), 0.3)

    def test_zeroed_gradient_is_caught(self):
        L = float64_learner(True)
        x, y = warm(L, stream('label'), 60)
        lay = L.layers[1]
        orig = lay.backward

        def broken(da):
            down = orig(da)
            lay.g['G'][:] = 0.0                      # one array's gradient lost
            return down
        lay.backward = broken
        worst, _, per = gradcheck(L, x, y)
        self.assertGreater(per['Governed.G'], 0.5)


class TestGate(unittest.TestCase):
    """C6: al-Tusi's couple. Within GATE_W examples of the stream's start (which counts as a change of the inputs),
    the 'input' parts of Echo are open and its 'quiet' part closed, so Echo must equal base15 to the bit; with a window
    of 2,500 examples the gates switch inside the run and the two must part (negative control)."""

    def test_closed_and_open_parts_are_exact(self):
        a, _ = losses(build(False, seed=1), stream('label', 1), 10000)
        b, _ = losses(build(True, seed=1), stream('label', 1), 10000)
        self.assertTrue(np.array_equal(a, b))

    def test_negative_control_short_window(self):
        spec = echo_spec(True)
        for name, kw in spec['parts']:
            if kw.get('when'):
                kw['when_w'] = 2500
        a, _ = losses(build(False, seed=1), stream('label', 1), 10000)
        b, _ = losses(build_spec(spec, seed=1), stream('label', 1), 10000)
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(np.array_equal(a[:2500], b[:2500]))


if __name__ == '__main__':
    unittest.main()


class TestUnitKeywords(unittest.TestCase):
    """C7: every unit is findable by one unique keyword that agrees with its mind number."""

    def test_every_unit_of_echo_has_a_registered_keyword(self):
        from echo.model import KEYS, ORIGIN
        from echo.units import KEY_RE, UNITS, keys_of, unit
        self.assertEqual(len(set(UNITS)), len(UNITS))
        for key in UNITS:
            self.assertRegex(key, KEY_RE)
            self.assertEqual(unit(key).KEY, key)
        for name, key in KEYS.items():                      # every spec name maps to a registered unit
            self.assertIn(key, UNITS)
            mind = ORIGIN[name][0]
            self.assertEqual(mind, UNITS[key][1])
            self.assertEqual(key.startswith('LM'), mind > 0)
        ks = keys_of(build(gated=True))
        for k in ks:
            self.assertIn(k.split('>')[-1], UNITS)
        self.assertEqual(sum(k.startswith('LM0328.couple(input)') for k in ks), 2)
        self.assertEqual(sum(k.startswith('LM0328.couple(quiet)') for k in ks), 1)
        self.assertFalse(any('couple' in k for k in keys_of(build(gated=False))))
