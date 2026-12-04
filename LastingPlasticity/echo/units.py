# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""The unit registry: one keyword per reusable unit, so a unit can be found, cited and reused outside Echo.

Keyword scheme
    LMnnnn.name   a unit translated from mind nnnn of the Encyclopedia of Lost Minds (four-digit chapter number,
                  as in the Encyclopedia's chapter files), e.g. LM0057.recenter is Protagoras' recenter
    STD.name      a standard method of the literature, re-implemented at batch size 1
    NAS.name      a unit the search itself produced (the rule box's rest-when-sure, the context bus)

Every unit class carries its keyword as the class attribute KEY, so a copied class keeps its provenance.

    from echo.units import unit, keys_of, table
    Recenter = unit('LM0057.recenter')     # the class
    keys_of(build())                        # the keywords of a built learner, in the order they act
    print(table())                          # every unit with its mind and role
"""
import re

from .core import CtxBus, FrozenLook, Gate
from .heads import Mihakk, PoolHead
from .layers import Daimon, Governed, Samanvaya, Standpoint, Transit
from .parts import (CBP, L2, SEWC, Bouleusis, Canon, Coherence, Computus, Habitus, Hadiqa, Irja, MCore, Mioni, Recenter,
                    Reins, RestWhenSure, Senses, Thabat, Thread, Univocal, Witness, Zad)

KEY_RE = re.compile(r'^(LM\d{4}|STD|NAS)\.[a-z][a-z0-9_]*$')

# keyword -> (class, mind number (0: not a mind), source, slot, plain technical role)
UNITS = {
    'LM0057.standpoint': (Standpoint, 57, 'Protagoras', 'layer', 'layer 1: online per-input standardisation'),
    'LM0004.governed': (Governed, 4, 'Ptahhotep', 'layer', 'layer 2: fast ReLU pathway times a slow-learning sigmoid gate'),
    'LM0134.daimon': (Daimon, 134, 'Apuleius', 'layer', 'layer 3: soft choice among K learned gain/shift re-framings, held near identity'),
    'LM0098.samanvaya': (Samanvaya, 98, 'the Brahma Sutra', 'read-out', 'quick, slow and periodically frozen heads mixed by a learned gate'),
    'LM0057.recenter': (Recenter, 57, 'Protagoras', 'plasticity', 're-take the input measure quickly after a loss change'),
    'LM0050.thread': (Thread, 50, 'Zengzi', 'auxiliary loss', 'reconstruct the input from the top hidden layer'),
    'LM0021.witness': (Witness, 21, 'Yajnavalkya', 'plasticity', 'per-unit step scales from recent weight movement, reset at loss changes'),
    'LM0018.coherence': (Coherence, 18, 'Zoroaster', 'auxiliary loss', 'first-layer read-out trained toward label and final answer'),
    'LM0197.irja': (Irja, 197, 'Abu Hanifa', 'consolidation', 'suspend consolidation while the evidence is unsettled'),
    'LM0192.computus': (Computus, 192, 'Bede', 'step size', 'read-out step boosted around the reckoned period of change'),
    'LM0194.bouleusis': (Bouleusis, 194, 'John of Damascus', 'step size', 'extra half-size steps on surprising examples'),
    'LM0218.thabat': (Thabat, 218, 'al-Kindi', 'consolidation', 'consolidation only as strong as the importance has been steady'),
    'LM0241.mioni': (Mioni, 241, 'Kamo no Yasunori', 'plasticity', 'body step x2 after the frozen look declares new inputs'),
    'LM0241.look': (FrozenLook, 241, 'Kamo no Yasunori', 'detector', 'frozen random-projection novelty detector on the raw input'),
    'LM0260.zad': (Zad, 260, 'Nasir Khusraw', 'step size', 'step multiplier from realised versus predicted loss decrease'),
    'LM0282.hadiqa': (Hadiqa, 282, 'Sanai of Ghazni', 'consolidation', 'confident naming errors teach the body only half'),
    'LM0306.mcore': (MCore, 306, 'Marie de France', 'consolidation', 'at a declared input change the core of the upper layers learns at 0.2 of the step for 3,000 examples'),
    'LM0332.transit': (Transit, 332, 'Ibn al-Nafis', 'layer wrap', 'top layer re-measured against a slow running ambient after input changes'),
    'LM0338.habitus': (Habitus, 338, 'Thomas Aquinas', 'consolidation', 'a per-class habitus damps the read-out update of settled classes'),
    'LM0353.univocal': (Univocal, 353, 'John Duns Scotus', 'step size', 'each unit update split into a turn of direction and a change of length'),
    'LM0360.reins': (Reins, 360, 'John the Blind', 'consolidation', 'a one-sided dead-zone tie of each unit to a slow anchor of itself'),
    'LM0345.canon': (Canon, 345, 'Araniko', 'plasticity', 'a reborn unit drawn from the per-input mean and spread of its layer\'s survivors'),
    'LM0351.mihakk': (Mihakk, 351, 'Ibn Taymiyya', 'read-out', 'classes read by agreement with a few retained, audited particulars'),
    'LM0328.couple': (Gate, 328, 'Nasir al-Din al-Tusi', 'gate', 'a part acts only on the kind of change it helps (input, quiet, named)'),
    'STD.sewc': (SEWC, 0, 'streaming EWC', 'consolidation', 'running Fisher and weight anchor (read-out; body)'),
    'STD.cbp': (CBP, 0, 'continual backprop', 'plasticity', 'replace the least useful mature units'),
    'STD.l2': (L2, 0, 'weight decay', 'consolidation', 'L2 on the read-out'),
    'STD.senses': (Senses, 0, 'one-sided CUSUM', 'detector', 'declares a lasting rise of the loss'),
    'NAS.restwhensure': (RestWhenSure, 0, 'rule box (search)', 'step size', 'skip the update when p(true class) > 0.95'),
    'NAS.pool': (PoolHead, 0, 'pooled read-out (search)', 'read-out', 'host and mind read-outs pooled as distributions, the mind capped at 0.3'),
    'NAS.ctxbus': (CtxBus, 0, 'context bus (search)', 'detector', 'declares input changes (LM0241.look) and relabellings (accuracy drop)'),
}


def _check():
    seen = set()
    for key, (cls, mind, _, _, _) in UNITS.items():
        if not KEY_RE.match(key):
            raise ValueError('bad unit keyword %r' % key)
        if getattr(cls, 'KEY', None) != key:
            raise ValueError('%s.KEY is %r, registry says %r' % (cls.__name__, getattr(cls, 'KEY', None), key))
        if key.startswith('LM') and int(key[2:6]) != mind:
            raise ValueError('%s: keyword and mind number disagree' % key)
        if cls in seen:
            raise ValueError('%s registered twice' % cls.__name__)
        seen.add(cls)


_check()


def unit(key):
    """The class registered under `key` (KeyError if unknown)."""
    return UNITS[key][0]


def key_of(obj):
    """The keyword of a unit class or instance; a gated part gives 'LM0328.couple(input)>KEY'."""
    if isinstance(obj, Gate):
        obj = obj.pl
    g = getattr(obj, '_when', None)
    k = getattr(obj, 'KEY', None) or getattr(type(obj), 'KEY', None)
    if g and not isinstance(obj, type):
        return '%s(%s)>%s' % (Gate.KEY, g[0], k)
    return k


def keys_of(learner):
    """The keywords of a built learner: its layers, its read-out, then its parts in the order they act (detectors
    such as NAS.ctxbus and STD.senses appear once a part has asked for them). A pooled read-out shows its two paths,
    e.g. 'LM0328.couple(named)>NAS.pool[LM0098.samanvaya + LM0351.mihakk]'."""
    h = learner.head
    head = [key_of(h)]
    if hasattr(h, 'A') and hasattr(h, 'B'):          # a pooled read-out: its host path, then its mind path
        head[0] = '%s[%s + %s]' % (head[0], key_of(h.A), key_of(h.B))
    return [key_of(x) for x in learner.layers] + head + [key_of(x) for x in learner.plugins]


def table():
    """Every unit, one line each: keyword, mind, slot, role."""
    rows = ['%-19s %-28s %-15s %s' % ('keyword', 'source', 'slot', 'role')]
    for key, (_, mind, src, slot, role) in UNITS.items():
        rows.append('%-19s %-28s %-15s %s' % (key, src + (' (%d)' % mind if mind else ''), slot, role))
    return '\n'.join(rows)
