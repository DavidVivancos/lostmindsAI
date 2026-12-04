# Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
# How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
# Artificiology Research: https://artificiology.com/
# Full Mind's Code: https://github.com/DavidVivancos/lostmindsai
"""Echo: a streaming continual learner assembled by a search over parts translated from historical minds.

    from echo import build, Stream, run
    L = build('echo', n_class=10, seed=0)            # Echo; 'base17', 'base16', 'couple' and 'base15' are the learners it grew from
    res = run(L, Stream('label', seed=0), 100000)     # average online accuracy and more
    unit('LM0057.recenter')                           # any unit by its keyword (see units.py)
"""
from .data import PROTOCOLS, Stream, available, load
from .model import BASE15, KEYS, ORIGIN, VARIANTS, build, build_spec, echo_spec
from .protocols import run, run_protocol
from .units import UNITS, keys_of, unit

__version__ = '4.0.0'
__all__ = ['build', 'build_spec', 'echo_spec', 'VARIANTS', 'BASE15', 'ORIGIN', 'KEYS', 'UNITS', 'unit', 'keys_of', 'Stream',
           'PROTOCOLS', 'run', 'run_protocol', 'load', 'available']
