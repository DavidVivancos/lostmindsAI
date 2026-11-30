# Echo: a streaming continual learner assembled from historical mind models
  Part Encyclopedia of Lost Minds: Echoes on AI By David Vivancos https://www.vivancos.com/
  How History's Greatest Thinkers Would Have Thought About AGI  https://lostmindsai.com
  Artificiology Research: https://artificiology.com/
  Code: https://github.com/DavidVivancos/lostmindsai

Echo learns from an endless stream one example at a time: it predicts, receives the label, updates, and is never told
that the task changed. There is no replay buffer and no task identity. It is the final learner of a 17-day search
over parts translated from the *Encyclopedia of Lost Minds*, a library of mind models of historical thinkers
(David Vivancos, Artificiology Research, 2026, http://lostmindsai.com).

This repository holds the learner, the four streaming protocols of the paper and a test suite. The search engine
that produced it is not included.

Repository: https://github.com/DavidVivancos/lostmindsAI/LastingPlasticity

> Paper: *Lost Minds, Lasting Plasticity: Evolving a Streaming Continual Learner from a Library of Historical Mind
> Models*, David Vivancos, Artificiology Research (preprint, 2026).

## Results (average online accuracy, batch 1, 10M steps unless marked)

| Learner | params | input-permuted MNIST | label-permuted MNIST | label-permuted EMNIST, 5M | EMNIST, 10M |
|---|---|---|---|---|---|
| Weight clipping (our run) | 99.7k | 0.839 | 0.975 | 0.606 | 0.623 |
| Continual backprop, 300-150 (our run) | 282k | 0.847 | 0.933 | – | – |
| FADE, its paper's network (our run) | 288k | – | – | 0.801 | 0.835 (1 seed) |
| FADE, published | 288k | – | – | 0.807 | – |
| **base15** (`build(gated=False)`) | 98.4k / 105k | **0.901** | 0.993 | 0.819 | 0.840 |
| **Echo** (`build(gated=True)`) | 98.4k / 105k | **0.901** | **0.994** | **0.831** | **0.855** |

Input-permuted MNIST: a new pixel permutation every 5,000 examples. Label-permuted streams: the class names are
reshuffled every 2,500 examples (EMNIST balanced has 47 classes). Means over 3 seeds on one machine (8 for
input-permuted MNIST). The paper's Table 1 has every baseline and the held-out tests.

On the 30-box search fleet, Echo against base15 on 10 paired seeds at 10M:

- EMNIST +0.0141 ± 0.0002 (Echo 0.8544 on those seeds, base15 0.8402 on 18); over the last 30% of the run +0.0170,
  with no seed negative.
- Label-permuted MNIST +0.0011 (last 30% +0.0008).
- Input-permuted MNIST identical.

## The learner

Three hidden layers of 90 units and a read-out, trained by plain SGD. A set of parts acts on the update.

![Echo's network: every unit as a keyword badge placed where it acts, and al-Tusi's couple](docs/echo_network.png)

*Left: the network, with every unit placed where it acts and coloured by family. Right: the couple. Parts tagged
`input` act only within 100,000 examples of a declared change of the inputs; the part tagged `quiet` only outside
them.*

**Unit keywords.** Every unit has one keyword, so it can be found, cited and reused outside Echo:

- `LMnnnn.name` is a unit translated from mind *nnnn* of the Encyclopedia (the four-digit chapter number), e.g.
  `LM0057.recenter` is Protagoras' recenter.
- `STD.name` is a standard method of the literature, re-implemented at batch size 1.
- `NAS.name` is a unit the search itself produced.

The keyword is the class attribute `KEY` of each unit, and `echo.units` resolves it:

```python
from echo import build, unit, keys_of
Recenter = unit('LM0057.recenter')       # the class, ready to plug into another learner
keys_of(build())                          # Echo's units in the order they act;
                                          # a gated part reads 'LM0328.couple(input)>LM0057.recenter'
```

| Keyword | Class | From | What it does |
|---|---|---|---|
| `LM0057.standpoint` | `Standpoint` layer | Protagoras (57) | online per-input standardisation |
| `LM0004.governed` | `Governed` layer | Ptahhotep (4) | ReLU pathway times a slow-learning sigmoid gate |
| `LM0134.daimon` | `Daimon` layer | Apuleius (134) | soft choice among 4 learned re-framings, held near identity |
| `LM0098.samanvaya` | `Samanvaya` read-out | the Brahma Sutra (98) | quick, slow and periodically frozen heads mixed by a learned gate |
| `STD.sewc` | `SEWC` x2 | streaming EWC | running Fisher and weight anchor, read-out and body |
| `STD.cbp` | `CBP` | continual backprop | replaces the least useful mature units |
| `STD.l2` | `L2` | weight decay | L2 on the read-out |
| `STD.senses` | `Senses` | one-sided CUSUM | declares a lasting rise of the loss (feeds recenter and witness) |
| `NAS.restwhensure` | `RestWhenSure` | the search's rule box | skips the update when p(true class) > 0.95 |
| `NAS.ctxbus` | `CtxBus` | the search | declares input changes (via `LM0241.look`) and relabellings |
| `LM0057.recenter` | `Recenter` | Protagoras (57) | re-takes the input measure quickly after a loss change |
| `LM0050.thread` | `Thread` | Zengzi (50) | auxiliary reconstruction of the input from the top layer |
| `LM0021.witness` | `Witness` | Yajnavalkya (21) | per-unit step sizes from recent weight movement |
| `LM0018.coherence` | `Coherence` | Zoroaster (18) | first-layer read-out trained toward label and final answer |
| `LM0197.irja` | `Irja` | Abu Hanifa (197) | suspends consolidation while the evidence is unsettled |
| `LM0192.computus` | `Computus` | Bede (192) | read-out step boosted around the reckoned period of change |
| `LM0194.bouleusis` | `Bouleusis` | John of Damascus (194) | extra half-size steps on surprising examples |
| `LM0218.thabat` | `Thabat` | al-Kindi (218) | consolidation only as strong as the importance has been steady |
| `LM0241.mioni` | `Mioni` | Kamo no Yasunori (241) | body step x2 after its frozen look declares new inputs |
| `LM0241.look` | `FrozenLook` | Kamo no Yasunori (241) | frozen random-projection novelty detector on the raw input |
| `LM0260.zad` | `Zad` | Nasir Khusraw (260) | step multiplier from realised versus predicted loss decrease |
| `LM0282.hadiqa` | `Hadiqa` (Echo only) | Sanai of Ghazni (282) | confident naming errors teach the body only half |
| `LM0328.couple` | `Gate` (Echo only) | Nasir al-Din al-Tusi (328) | gates a part by the kind of change the context bus declares |

**The couple.** Echo is base15 with three gates. The body anchor and `Recenter` act only within 100,000 examples of
a change of the inputs declared by the context bus. `Hadiqa` acts only outside those windows. A closed part is
exactly the learner without it. So on input-permuted MNIST Echo *is* base15, bit for bit. On the label-permuted
streams it is base15 without the two input-side parts and with `Hadiqa`.

The names are mnemonic. Each part is a translation of a chapter, not the figure's own method.

## Install and run

Python 3.8+ and NumPy only.

```bash
pip install numpy
python -m unittest discover -s tests -v          # about one minute; MNIST tests are skipped without the data
```

```python
from echo import build, Stream, run
st = Stream('label', seed=0)                     # perm | label | elabel | perm60k
L = build(gated=True, n_class=st.n_class, seed=0)
res = run(L, st, steps=100000, report_every=25000)
print(res['accuracy'], res['late'])
```

```bash
python scripts/run_protocol.py --protocol elabel --seed 0 --steps 5000000      # FADE's horizon
python scripts/run_protocol.py --protocol perm --seed 0 --steps 10000000 --base15
```

**Data.** Put the original gzipped IDX files in `./data` or point `$ECHO_DATA` at them:

- MNIST: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`
- EMNIST balanced: `emnist-balanced-train-images-idx3-ubyte.gz`, `emnist-balanced-train-labels-idx1-ubyte.gz`, or NIST's `gzip.zip`

Nothing is downloaded by the code.

**Time.** One example takes about 1 ms on one core, so 10M steps take two to five hours depending on load. Run one
process per core. A step costs about five times a plain MLP of the same size, and the learner keeps about 0.6M numbers
of state (anchors, importances, running statistics) beside its parameters.

## What the tests check

`tests/test_correctness.py` needs no data; it builds synthetic MNIST-shaped streams. It checks:

- **Gradients.** The analytic gradient of all 24 trained arrays agrees with central finite differences in float64,
  at initialisation and after training, for base15 and Echo (worst gap about 2e-5).
- **Determinism and size.** The same seed gives an identical run. Parameter counts are 98,397 and 105,131.
- **Learning.** A label-permuted synthetic stream is learned far above chance. With shuffled labels, accuracy stays
  at chance.
- **Mutants.** A sign-flipped update, a zero step and one zeroed gradient are each caught.
- **The gate.** Within the first 100,000 examples Echo equals base15 to the bit. A short-window negative control
  must differ.
- **Unit keywords.** Every unit has one unique keyword that matches its mind number, and the registry resolves it.

`tests/test_reference.py` runs when MNIST is present. It checks two things:

- On input-permuted MNIST Echo is base15 bit for bit, with the gates open 100% and 0% of the time.
- Short runs match `reference/reference.json` within a tolerance.

**Verification against the search engine.** On one machine (Python 3.13, NumPy 2.5.3), this package and the
search's own engine gave identical losses on every example of 150,000-step runs of base15 and Echo, on input- and
label-permuted MNIST (seed 0). The record is in `reference/engine_identity.json`. Across machines, floating-point
differences grow on input-permuted streams, so expect agreement to about 1e-3 there and 1e-4 on label streams.

## Citation

```bibtex
@article{vivancos2026lostminds,
  title   = {Lost Minds, Lasting Plasticity: Evolving a Streaming Continual Learner from a Library of Historical Mind Models},
  author  = {Vivancos, David},
  journal = {preprint},
  year    = {2026},
  url     = {https://github.com/DavidVivancos/lostmindsAI/LastingPlasticity}
}
@misc{vivancos2026encyclopedia,
  title   = {Encyclopedia of Lost Minds: Echoes on AI},
  author  = {Vivancos, David},
  year    = {2026},
  note    = {Artificiology Research, \url{http://lostmindsai.com}}
}
```

When you reuse a unit, please cite it by its keyword (e.g. `LM0328.couple`) together with the paper.

MIT license.
