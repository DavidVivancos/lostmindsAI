"""Echo: the final learner of the search, and its ungated form (base15).
  Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
   How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
   Artificiology Research: https://artificiology.com/
   Code: https://github.com/DavidVivancos/lostmindsai
    build(gated=True, n_class=10, seed=0)   a fresh learner. gated=False gives base15, the learner the search found by
                                            day 15 (confirmed on 18 seeds on the fleet); gated=True adds al-Tusi's couple
                                            (the "couple trio"), the day-17 result: identical to base15 wherever the
                                            inputs change, and better wherever only the names of the classes change.

The spec is plain data, so every number of the learner is visible in one place. Each entry names the mind it comes
from (the number is the chapter of the Encyclopedia of Lost Minds); 0 marks a standard method. KEYS gives each spec
name its unit keyword (LMnnnn.name for a mind's unit, STD.name for a standard method, NAS.name for the search's own
finds; see units.py).
"""
import copy

import numpy as np

from .core import F32, GATE_W, Gate, Learner, SGD
from .layers import Daimon, Governed, Samanvaya, Standpoint
from .parts import (CBP, L2, SEWC, Bouleusis, Coherence, Computus, Hadiqa, Irja, Mioni, Recenter, RestWhenSure,
                    Thabat, Thread, Witness, Zad)

N_IN = 784

LAYERS = {'standpoint': Standpoint, 'governed': Governed, 'daimon': Daimon}
HEADS = {'samanvaya': Samanvaya}
PARTS = {'sewc': SEWC, 'cbp': CBP, 'rule': RestWhenSure, 'l2': L2, 'recenter': Recenter, 'thread': Thread,
         'witness': Witness, 'coherence': Coherence, 'irja': Irja, 'computus': Computus, 'bouleusis': Bouleusis,
         'thabat': Thabat, 'mioni': Mioni, 'zad': Zad, 'hadiqa': Hadiqa}

# base15 (config fc2c6e8572 of the search): the numbers are the ones the search settled on.
BASE15 = {
    'hidden': [90, 90, 90],
    'layer': ['standpoint', 'governed', 'daimon'],
    'layer_kw': [{'rate': 0.0005537, 'floor': 0.48293, 'gain': 0.70032}, {'slow': 0.1, 'lam': 0.01}, {}],
    'head': 'samanvaya',
    'head_kw': {'fast': 7.3176, 'slow': 0.12196, 'inscribe': 20000, 'stab': 3.0},
    'lr': 0.0060416,
    'parts': [
        ['sewc', {'lam': 3.6141, 'beta_f': 0.99982, 'beta_w': 0.99997, 'every': 2, 'where': 'head'}],
        ['sewc', {'lam': 0.9035, 'beta_f': 0.99982, 'beta_w': 0.99997, 'every': 2, 'where': 'body'}],
        ['cbp', {'rate': 1e-05, 'maturity': 384, 'bias_fix': True}],
        ['rule', {'rate': 0.95}],
        ['l2', {'lam': 0.0001, 'where': 'head'}],
        ['recenter', {'boost': 58.511, 'settle': 1053}],
        ['thread', {}],
        ['witness', {'lo': 0.21531, 'hi': 3.1541}],
        ['coherence', {'mu': 0.1, 'kappa': 0.1}],
        ['irja', {}],
        ['computus', {}],
        ['bouleusis', {}],
        ['thabat', {}],
        ['mioni', {}],
        ['zad', {'kappa': 0.1}],
    ],
}

# Where each piece comes from: (mind number, mind, plain technical role). 0 = a standard method.
ORIGIN = {
    'standpoint': (57, 'Protagoras', 'layer 1: online per-input standardisation'),
    'governed': (4, 'Ptahhotep', 'layer 2: fast ReLU pathway times a slow-learning sigmoid gate'),
    'daimon': (134, 'Apuleius', 'layer 3: soft choice among K learned gain/shift re-framings, held near identity'),
    'samanvaya': (98, 'the Brahma Sutra', 'read-out: quick, slow and periodically frozen heads mixed by a learned gate'),
    'sewc': (0, 'streaming EWC', 'running Fisher and weight anchor (read-out; body)'),
    'cbp': (0, 'continual backprop', 'replace the least useful mature units'),
    'rule': (0, 'rule box (search)', 'skip the update when p(true class) > 0.95'),
    'l2': (0, 'weight decay', 'L2 on the read-out'),
    'recenter': (57, 'Protagoras', 're-take the input measure quickly after a loss change'),
    'thread': (50, 'Zengzi', 'auxiliary input reconstruction from the top hidden layer'),
    'witness': (21, 'Yajnavalkya', 'per-unit step scales from recent weight movement, reset at loss changes'),
    'coherence': (18, 'Zoroaster', 'first-layer read-out trained toward label and final answer'),
    'irja': (197, 'Abu Hanifa', 'suspend consolidation while the evidence is unsettled'),
    'computus': (192, 'Bede', 'read-out step boosted around the reckoned period of change'),
    'bouleusis': (194, 'John of Damascus', 'extra half-size steps on surprising examples'),
    'thabat': (218, 'al-Kindi', 'consolidation only as strong as the importance has been steady'),
    'mioni': (241, 'Kamo no Yasunori', 'frozen random-projection novelty detector; body step x2 after input change'),
    'zad': (260, 'Nasir Khusraw', 'step multiplier from realised versus predicted loss decrease'),
    'hadiqa': (282, 'Sanai of Ghazni', 'confident naming errors teach the body only half'),
    'gate': (328, 'Nasir al-Din al-Tusi', 'gates a part by the kind of change declared by the context bus'),
}


# spec name -> unit keyword (the same keyword is the class attribute KEY of the unit)
KEYS = dict({name: cls.KEY for name, cls in list(LAYERS.items()) + list(HEADS.items()) + list(PARTS.items())},
            gate=Gate.KEY)


def echo_spec(gated=True):
    """The spec of Echo (gated=True) or of base15 (gated=False). The couple trio: the body anchor (sewc on the hidden
    layers) and recenter act only within GATE_W examples of a declared change of the inputs; hadiqa only outside."""
    s = copy.deepcopy(BASE15)
    if gated:
        for name, kw in s['parts']:
            if (name == 'sewc' and kw.get('where') == 'body') or name == 'recenter':
                kw['when'] = 'input'          # gated in place: the order of the parts is kept
        s['parts'].append(['hadiqa', {'when': 'quiet'}])
    return s


def build_spec(spec, seed=0, n_class=10, dtype=F32):
    """A fresh learner for a spec. The random stream (seed, 7) draws the layers, the read-out and then the parts, in
    that order, as in the search; the same seed gives the same learner on the same machine."""
    rng = np.random.default_rng([int(seed), 7])
    layers, n = [], N_IN
    for name, kw, h in zip(spec['layer'], spec['layer_kw'], spec['hidden']):
        lay = LAYERS[name](n, int(h), rng, dtype=dtype, **kw)
        layers.append(lay)
        n = lay.n_out
    head = HEADS[spec['head']](n, int(n_class), rng, dtype=dtype, **spec['head_kw'])
    parts = []
    for name, kw in spec['parts']:
        kw = dict(kw)
        when, when_w = kw.pop('when', None), int(kw.pop('when_w', GATE_W))
        pl = PARTS[name](**kw)
        if when:
            if when not in ('input', 'quiet'):
                raise ValueError('when must be input or quiet, not %r' % (when,))
            pl._when = (when, when_w)
        parts.append(pl)
    return Learner(layers, head, SGD(lr=spec['lr']), parts, rng, dtype=dtype)


def build(gated=True, n_class=10, seed=0):
    """Echo (gated=True, the final learner) or base15 (gated=False)."""
    return build_spec(echo_spec(gated), seed=seed, n_class=n_class)
