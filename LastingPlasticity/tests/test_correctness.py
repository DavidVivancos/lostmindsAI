# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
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
    C8  waiting for a change of the inputs: Marie de France's mcore (base16) and the perm pair with transit (Echo) never
        act on a stream whose inputs never change (couple, base16 and Echo are then one learner to the bit); on an
        input-permuted stream each is its host until the first declared change of the inputs, then acts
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
    """n steps of the stream (across its chunks of 2,500), then the next example."""
    c, i = 0, 0
    xs, ys, _ = st.chunk(0)
    for _ in range(n + 1):
        if i == len(xs):
            c, i = c + 1, 0
            xs, ys, _ = st.chunk(c)
        if _ == n:
            break
        L.step(xs[i].astype(np.float64), int(ys[i]))
        i += 1
    return xs[i].astype(np.float64), int(ys[i])


class TestGradients(unittest.TestCase):
    """C1: the backward pass of every layer, the read-out and every loss part agrees with finite differences."""

    def _check(self, variant, n_warm, protocol='label'):
        L = float64_learner(variant)
        x, y = warm(L, stream(protocol, centre=(protocol == 'perm')), n_warm)
        worst, count, per = gradcheck(L, x, y)
        n_arrays = sum(1 for _, _, m in L.plist if m != 0.0)
        self.assertEqual(len(per), n_arrays)                  # every trained array was checked
        self.assertGreater(count, 20 * n_arrays // 2)
        self.assertLess(worst, TOL, 'worst relative gap %.2e: %s' % (worst, {k: v for k, v in per.items() if v > TOL}))

    def test_base15_at_init(self):
        self._check('base15', 0)

    def test_base15_after_training(self):
        self._check('base15', 120)

    def test_echo_after_training(self):
        self._check('echo', 120)

    def test_echo_after_input_changes(self):
        # past the first declared change of the inputs: transit, the pair and mcore have state of their own
        self._check('echo', 6500, 'perm')

    def test_base17_after_input_changes(self):
        self._check('base17', 6500, 'perm')


class TestDeterminism(unittest.TestCase):
    """C2."""

    def test_same_seed_same_run(self):
        a, _ = losses(build('echo', seed=3), stream('label', 3), 5000)
        b, _ = losses(build('echo', seed=3), stream('label', 3), 5000)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.isfinite(a).all())

    def test_other_seed_other_run(self):
        a, _ = losses(build('echo', seed=3), stream('label', 3), 2500)
        b, _ = losses(build('echo', seed=4), stream('label', 3), 2500)
        self.assertFalse(np.array_equal(a, b))

    def test_parameter_count(self):
        self.assertEqual(build('echo', n_class=10).n_params(), 98409)       # the pool's share and mihakk's s and c
        self.assertEqual(build('echo', n_class=47).n_params(), 105180)
        self.assertEqual(build('base17', n_class=10).n_params(), 98397)
        self.assertEqual(build('base17', n_class=47).n_params(), 105131)
        self.assertEqual(build('base15', n_class=10).n_params(), 98397)


class TestLearning(unittest.TestCase):
    """C3 and C4: it learns where there is something to learn, and only there."""

    def test_learns_label_permuted_stream(self):
        L = build('echo', seed=0)
        _, hits = losses(L, stream('label', 0), 15000)
        late = hits[-5000:].mean()
        self.assertGreater(late, 0.6, 'late online accuracy %.3f' % late)
        self.assertTrue(L.finite())

    def test_shuffled_labels_stay_at_chance(self):
        st = stream('label', 0)
        st.y = np.random.default_rng(9).integers(0, 10, st.y.shape[0])     # labels independent of the inputs
        _, hits = losses(build('echo', seed=0), st, 10000)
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
        L = build('echo', seed=0)
        L.stepper.__class__ = SignFlippedSGD
        self.assertLess(self._late(L), 0.3)

    def test_zero_step_is_caught(self):
        L = build('echo', seed=0)
        L.stepper.lr = 0.0
        self.assertLess(self._late(L), 0.3)

    def test_zeroed_gradient_is_caught(self):
        L = float64_learner('echo')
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
    the 'input' parts of base17 are open (the pair and transit, closed until a declared change, never open on label) and
    its 'quiet' part closed, so base17 must equal base15 to the bit; with a window of 2,500 examples the gates switch
    inside the run and the two must part (negative control). (Echo itself differs from the first rebirth on: canon acts
    at every unit reset, gated or not.)"""

    def test_closed_and_open_parts_are_exact(self):
        a, _ = losses(build('base15', seed=1), stream('label', 1), 10000)
        b, _ = losses(build('base17', seed=1), stream('label', 1), 10000)
        self.assertTrue(np.array_equal(a, b))

    def test_negative_control_short_window(self):
        spec = echo_spec('base17')
        for name, kw in spec['parts']:
            if kw.get('when'):
                kw['when_w'] = 2500
        a, _ = losses(build('base15', seed=1), stream('label', 1), 10000)
        b, _ = losses(build_spec(spec, seed=1), stream('label', 1), 10000)
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(np.array_equal(a[:2500], b[:2500]))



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
        ks = keys_of(build('echo'))
        for k in ks:
            for part in k.split('>')[-1].replace('[', ' ').replace(']', ' ').replace('+', ' ').split():
                self.assertIn(part, UNITS)
        # Echo: the body anchor, recenter, transit and the pair gated 'input'; hadiqa 'quiet'; the pool and canon 'named'
        self.assertEqual(sum(k.startswith('LM0328.couple(input)') for k in ks), 6)
        self.assertEqual(sum(k.startswith('LM0328.couple(quiet)') for k in ks), 1)
        self.assertEqual(sum(k.startswith('LM0328.couple(named)') for k in ks), 2)
        for key in ('LM0306.mcore', 'LM0328.couple(input)>LM0332.transit', 'LM0328.couple(input)>LM0338.habitus',
                    'LM0328.couple(input)>LM0353.univocal', 'LM0328.couple(input)>LM0360.reins',
                    'LM0328.couple(named)>NAS.pool[LM0098.samanvaya + LM0351.mihakk]', 'LM0328.couple(named)>LM0345.canon'):
            self.assertIn(key, ks)
        k17 = keys_of(build('base17'))
        self.assertEqual(sum(k.startswith('LM0328.couple(input)') for k in k17), 6)
        self.assertFalse(any('named' in k for k in k17))
        k16 = keys_of(build('base16'))
        self.assertEqual(sum(k.startswith('LM0328.couple(input)') for k in k16), 2)
        self.assertIn('LM0306.mcore', k16)
        self.assertNotIn('LM0306.mcore', keys_of(build('couple')))
        self.assertFalse(any('couple' in k for k in keys_of(build('base15'))))


class TestWaitForInputChange(unittest.TestCase):
    """C8: Marie de France's mcore (base16) and the perm pair with transit (base17) wait for a declared change of the
    inputs, then act: where the inputs never change, couple, base16 and base17 are one learner to the bit."""

    @classmethod
    def setUpClass(cls):
        cls.lab, cls.per, cls.L = {}, {}, {}
        for v in ('couple', 'base16', 'base17'):
            cls.lab[v], _ = losses(build(v, seed=2), stream('label', 2), 10000)
            cls.L[v] = build(v, seed=2)
            cls.per[v], _ = losses(cls.L[v], stream('perm', 2, centre=True), 10000)

    def test_identical_where_inputs_never_change(self):
        self.assertTrue(np.array_equal(self.lab['couple'], self.lab['base16']))
        self.assertTrue(np.array_equal(self.lab['base16'], self.lab['base17']))

    def test_mcore_acts_after_the_first_declared_input_change(self):
        a, b, L = self.per['couple'], self.per['base16'], self.L['base16']
        self.assertGreaterEqual(L.stats()['ctx_input'], 1.0)      # the bus saw the new permutation
        self.assertTrue(np.array_equal(a[:5000], b[:5000]))      # the first permutation: nothing declared yet
        self.assertFalse(np.array_equal(a, b))
        self.assertGreater(L.stats()['mcore_held'], 0.1)          # the core is held for 3,000 examples per change

    def test_pair_and_transit_act_after_the_first_declared_input_change(self):
        a, b, st = self.per['base16'], self.per['base17'], self.L['base17'].stats()
        self.assertTrue(np.array_equal(a[:5000], b[:5000]))      # closed from the stream's start
        self.assertFalse(np.array_equal(a, b))
        for name in ('open_habitus', 'open_univocal', 'open_reins', 'open_transit'):
            self.assertGreater(st[name], 0.1)                     # open from the first declared change on



class TestNamedGate(unittest.TestCase):
    """C9: Echo's pooled mihakk read-out and canon sit behind 'named', the plateau of a naming: shut wherever the inputs
    change, shut in the opening after each declared relabelling, open on the plateau between. Canon still acts at every
    unit that continual backprop rebirths (a reset reaches every part, gated or not)."""

    def test_shut_on_perm(self):
        L = build('echo', seed=1)
        losses(L, stream('perm', 1, centre=True), 7500)
        st = L.stats()
        self.assertEqual(st['open_pool'], 0.0)
        self.assertEqual(st['m.mihakk_cover'], 0.0)           # no witness was ever retained

    def test_opens_on_the_plateau_of_a_naming(self):
        import echo.core as core
        keep = core.GATE_W
        core.GATE_W = 3000                                    # shorten the start-up window so a short run reaches it
        try:
            L = build('echo', seed=1)
            losses(L, stream('label', 1), 20000)
        finally:
            core.GATE_W = keep
        st = L.stats()
        self.assertGreater(st['ctx_relabel'], 2.0)            # the bus declared relabellings
        self.assertGreater(st['open_pool'], 0.3)              # open on the plateaus
        self.assertLess(st['open_pool'], 0.95)                # shut in each opening
        self.assertGreater(st['m.mihakk_cover'], 0.1)
        self.assertGreater(st['canon_reborn'], 0.0)            # canon reshaped the units continual backprop rebirthed


if __name__ == '__main__':
    unittest.main()
