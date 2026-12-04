# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Echo: the final learner of the search, and the learners it grew from.

    build(variant='echo', n_class=10, seed=0)   a fresh learner:
        'echo'    the final learner (the search's base18, day 20): base17 with univocal turned 0.5, and Ibn Taymiyya's
                  read-out of retained particulars (mihakk, pooled with samanvaya) and Araniko's canon behind the
                  'named' gate, which opens on the plateau of a naming: never where the inputs change, and not in the
                  opening after a relabelling.
        'base17'  base16 + the perm pair (Aquinas' habitus, Duns Scotus' univocal, John the Blind's reins) + Ibn
                  al-Nafis' transit around the top layer, all acting only after a declared change of the inputs (day 19).
        'base16'  base15 + al-Tusi's couple + Marie de France's mcore (day 18; 15 fleet seeds, 8 perm seeds here).
        'couple'  base15 + al-Tusi's couple (the "couple trio", day 17): identical to base15 wherever the inputs
                  change, better wherever only the names of the classes change.
        'base15'  the learner the search found by day 15 (confirmed on 18-26 fleet seeds).
    On any stream whose inputs never change, base17, base16 and 'couple' are the same learner to the bit: mcore, the
    pair and transit all wait for a declared change of the inputs (the stream's start does not count for the pair and
    transit). On input-permuted streams they act. Echo's mihakk read-out acts only on the plateau of a naming; canon
    acts whenever continual backprop rebirths a unit (a reset reaches every part, gated or not).

The spec is plain data, so every number of the learner is visible in one place. Each entry names the mind it comes
from (the number is the chapter of the Encyclopedia of Lost Minds); 0 marks a standard method. KEYS gives each spec
name its unit keyword (LMnnnn.name for a mind's unit, STD.name for a standard method, NAS.name for the search's own
finds; see units.py).
"""
import copy

import numpy as np

from .core import F32, GATE_W, Gate, Learner, SGD, WrapLayer
from .heads import Mihakk, PoolHead
from .layers import Daimon, Governed, Samanvaya, Standpoint, Transit
from .parts import (CBP, L2, SEWC, Bouleusis, Canon, Coherence, Computus, Habitus, Hadiqa, Irja, MCore, Mioni,
                    Recenter, Reins, RestWhenSure, Thabat, Thread, Univocal, Witness, Zad)

N_IN = 784

LAYERS = {'standpoint': Standpoint, 'governed': Governed, 'daimon': Daimon, 'transit': Transit}
HEADS = {'samanvaya': Samanvaya, 'pool': PoolHead, 'mihakk': Mihakk}
PARTS = {'sewc': SEWC, 'cbp': CBP, 'rule': RestWhenSure, 'l2': L2, 'recenter': Recenter, 'thread': Thread,
         'witness': Witness, 'coherence': Coherence, 'irja': Irja, 'computus': Computus, 'bouleusis': Bouleusis,
         'thabat': Thabat, 'mioni': Mioni, 'zad': Zad, 'hadiqa': Hadiqa, 'mcore': MCore, 'habitus': Habitus,
         'univocal': Univocal, 'reins': Reins, 'canon': Canon}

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
    'mcore': (306, 'Marie de France', 'at a declared input change the core of the upper layers learns at 0.2 of the step'),
    'transit': (332, 'Ibn al-Nafis', 'the top layer re-measured against a slow running ambient after input changes'),
    'habitus': (338, 'Thomas Aquinas', 'a per-class habitus damps the read-out update of settled classes'),
    'univocal': (353, 'John Duns Scotus', 'each unit update split into a turn of direction and a change of length'),
    'reins': (360, 'John the Blind', 'a one-sided dead-zone tie of each unit to a slow anchor of itself'),
    'gate': (328, 'Nasir al-Din al-Tusi', 'gates a part by the kind of change declared by the context bus'),
    'pool': (0, 'pooled read-out (search)', 'host and mind read-outs pooled as distributions, the mind capped at smax'),
    'mihakk': (351, 'Ibn Taymiyya', 'classes read by agreement with a few retained, audited particulars'),
    'canon': (345, 'Araniko', 'a reborn unit drawn from the per-input mean and spread of its layer\'s survivors'),
}


# spec name -> unit keyword (the same keyword is the class attribute KEY of the unit)
KEYS = dict({name: cls.KEY for name, cls in list(LAYERS.items()) + list(HEADS.items()) + list(PARTS.items())},
            gate=Gate.KEY)


VARIANTS = ('echo', 'base17', 'base16', 'couple', 'base15')


def echo_spec(variant='echo'):
    """The spec of a variant. The couple trio: the body anchor (sewc on the hidden layers) and recenter act only within
    GATE_W examples of a declared change of the inputs; hadiqa only outside them. base16 adds mcore last. base17 wraps
    the top layer in transit and adds the perm pair, all gated 'input' without the stream's start. Echo (base18) turns
    univocal 0.5 and adds the pooled mihakk read-out and canon behind 'named' (100 per mille of the relabel spacing)."""
    if variant not in VARIANTS:
        raise ValueError('variant must be one of %s, not %r' % (VARIANTS, variant))
    s = copy.deepcopy(BASE15)
    if variant in ('couple', 'base16', 'base17', 'echo'):
        for name, kw in s['parts']:
            if (name == 'sewc' and kw.get('where') == 'body') or name == 'recenter':
                kw['when'] = 'input'          # gated in place: the order of the parts is kept
        s['parts'].append(['hadiqa', {'when': 'quiet'}])
    if variant in ('base16', 'base17', 'echo'):
        s['parts'].append(['mcore', {}])
    if variant in ('base17', 'echo'):
        s['layer'][2] = 'transit'
        s['layer_kw'][2] = {'mix': 0.5, 'rate': 0.005, 'inner': 'daimon', 'inner_kw': {}, 'when': 'input',
                            'when_start': False}
        s['parts'] += [['habitus', {'when': 'input', 'when_start': False}],
                       ['univocal', {'turn': 0.3, 'degree': 1.0, 'when': 'input', 'when_start': False}],
                       ['reins', {'radius': 0.15, 'when': 'input', 'when_start': False}]]
    if variant == 'echo':
        for name, kw in s['parts']:
            if name == 'univocal':
                kw['turn'] = 0.5
        s['head'] = 'pool'
        s['head_kw'] = {'host': 'samanvaya', 'host_kw': s['head_kw'], 'mind': 'mihakk', 'mind_kw': {'k': 3, 'audit': 0.2},
                        's0': 0.05, 'smax': 0.3, 'split': 2, 'when': 'named', 'when_w': 100}
        s['parts'].append(['canon', {'when': 'named', 'when_w': 100}])
    return s


def build_spec(spec, seed=0, n_class=10, dtype=F32):
    """A fresh learner for a spec. The random stream (seed, 7) draws the layers, the read-out and then the parts, in
    that order, as in the search; the same seed gives the same learner on the same machine."""
    rng = np.random.default_rng([int(seed), 7])
    layers, n = [], N_IN
    for name, kw, h in zip(spec['layer'], spec['layer_kw'], spec['hidden']):
        kw = dict(kw)
        lwhen, lw = kw.pop('when', None), int(kw.pop('when_w', GATE_W))
        lstart = bool(kw.pop('when_start', True))
        lay = LAYERS[name](n, int(h), rng, dtype=dtype, **kw)
        if lwhen:
            if lwhen not in Gate.KINDS or not isinstance(lay, WrapLayer):
                raise ValueError('only a wrap layer can be gated (input or quiet), not %s with %r' % (name, lwhen))
            lay._when = (lwhen, lw) if lstart else (lwhen, lw, False)
        layers.append(lay)
        n = lay.n_out
    hkw = dict(spec['head_kw'])
    hwhen, hw = hkw.pop('when', None), int(hkw.pop('when_w', GATE_W))
    hstart = bool(hkw.pop('when_start', True))
    head = HEADS[spec['head']](n, int(n_class), rng, dtype=dtype, **hkw)
    if hwhen:
        if hwhen not in Gate.KINDS or not isinstance(head, PoolHead):
            raise ValueError('only a pooled read-out can be gated, not %s with %r' % (spec['head'], hwhen))
        head._when = (hwhen, hw) if hstart else (hwhen, hw, False)
    parts = []
    for name, kw in spec['parts']:
        kw = dict(kw)
        when, when_w = kw.pop('when', None), int(kw.pop('when_w', GATE_W))
        when_start = bool(kw.pop('when_start', True))
        pl = PARTS[name](**kw)
        if when:
            if when not in Gate.KINDS:
                raise ValueError('when must be one of %s, not %r' % (Gate.KINDS, when))
            pl._when = (when, when_w) if when_start else (when, when_w, False)
        parts.append(pl)
    return Learner(layers, head, SGD(lr=spec['lr']), parts, rng, dtype=dtype)


def build(variant='echo', n_class=10, seed=0):
    """A fresh learner: 'echo' (the final learner, base18), 'base17', 'base16', 'couple' (base15 + the couple) or
    'base15'."""
    return build_spec(echo_spec(variant), seed=seed, n_class=n_class)
