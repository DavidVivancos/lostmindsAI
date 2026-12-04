# Echo: a streaming continual learner assembled from historical mind models

Echo learns from an endless stream one example at a time: it predicts, receives the label, updates, and is never told
that the task changed. There is no replay buffer and no task identity. It is the final learner of a 20-day search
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
| **base15** (`build('base15')`) | 98.4k / 105k | 0.901 | 0.993 | 0.819 | 0.840 |
| **couple learner** (`build('couple')`) | 98.4k / 105k | 0.901 | **0.994** | **0.831** | **0.855** |
| **base16** (`build('base16')`, + mcore) | 98.4k / 105k | 0.904 | **0.994** | 0.831 | 0.855 |
| **base17** (`build('base17')`, + the pair, transit) | 98.4k / 105k | **0.909** | **0.994** | 0.831 | 0.855 |
| **Echo** (`build()`, the search's base18) | 98.4k / 105k | **0.909** | **0.994** | **0.836** | **0.860** |

Input-permuted MNIST: a new pixel permutation every 5,000 examples. Label-permuted streams: the class names are
reshuffled every 2,500 examples (EMNIST balanced has 47 classes). Means over 3 seeds on one machine (8 for
base15 and base16 on input-permuted MNIST; Echo against base17, 5). On the label-permuted streams base17 is base16,
bit for bit. The paper's Table 1 has every baseline and the held-out tests.

Echo against base17 on one machine (5 seeds): EMNIST +0.0051 ± 0.0005 (0.8595; 0.8364 at FADE's 5M), label
+0.0000, input-permuted MNIST −0.0008 ± 0.0007 (0.9085); score9 (the mean of the three) 0.9193 → 0.9207, every seed
positive. With 60,000 examples per task Echo trails base17: 0.956 against 0.959 online, 0.961 against 0.966 held-out.
That cost is Araniko's canon: its gate does not withhold the unit-reset hook, its only hook, so canon acts on every
stream (see "Known issue" below).

On the 30-box search fleet, races from scratch to 10M on paired seeds:

- **The read-out (base17 + mihakk-strict + canon behind `named`, against base17), EMNIST:** +0.0048 ± 0.0003 on 18 of
  18 seeds (0.8590); label +0.0000 on 19 seeds. **univocal turned 0.5, input-permuted MNIST:** +0.0003 ± 0.0003 over
  the run, +0.0019 ± 0.0003 over the last 30% (16 of 16 seeds).

- **The pair (base17 against base16), input-permuted MNIST:** +0.0035 ± 0.0006 on 9 of 9 seeds (base17 0.9086). It is
  front-loaded: +0.0121 at 1M, +0.0064 at 4M, +0.0010 ± 0.0005 over the last 30%. On one machine, +0.0052 ± 0.0013
  on 3 of 3 seeds. Label-permuted MNIST and EMNIST: identical to base16 on 8 of 9 and 9 of 9 seeds (on the ninth
  label seed two false input alarms opened the pair: −0.00006).
- **The core (base16 against base15), input-permuted MNIST:** +0.0024 ± 0.0007 on 15 seeds; over the last 30% of
  the run +0.0034 ± 0.0006, 14 of 15 seeds positive. The couple learner is base15 there, bit for bit.
- **The couple, EMNIST:** +0.0140 ± 0.0001; last 30% +0.0169, every seed positive. Label-permuted MNIST +0.0011.
  The core and the pair never act where the inputs do not change.

## The learner

Three hidden layers of 90 units and a read-out, trained by plain SGD. A set of parts acts on the update.

![Echo's network: every unit as a keyword badge placed where it acts, and al-Tusi's couple](docs/echo_network.png)

*Left: the network, with every unit placed where it acts and coloured by family. Right: the couple, the core, the
pair and the read-out. Parts tagged `input` act only within 100,000 examples of a declared change of the inputs (the
stream's start counts for the couple's two parts, not for the pair and transit); the part tagged `quiet` only outside
them; `mcore` holds the core for 3,000 examples after each declared change of the inputs; parts tagged `named` (the
orange bar) act only on the plateau of a naming, never where the inputs change and not in the opening after a
relabelling. Canon's `named` tag is nominal (see "Known issue").*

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
| `LM0282.hadiqa` | `Hadiqa` | Sanai of Ghazni (282) | confident naming errors teach the body only half |
| `LM0306.mcore` | `MCore` (base16, base17, Echo) | Marie de France (306) | holds the core of the upper layers for 3,000 examples after an input change |
| `LM0332.transit` | `Transit` layer wrap (base17, Echo) | Ibn al-Nafis (332) | re-measures the top layer's output against a slow running ambient |
| `LM0338.habitus` | `Habitus` (base17, Echo) | Thomas Aquinas (338) | a per-class habitus damps the read-out update of settled classes |
| `LM0353.univocal` | `Univocal` (base17, Echo) | John Duns Scotus (353) | splits each unit update into a turn (0.3 of the step in base17, 0.5 in Echo) and a change of length |
| `LM0360.reins` | `Reins` (base17, Echo) | John the Blind (360) | ties each unit to a slow anchor of itself, slack within radius 0.15 |
| `LM0351.mihakk` | `Mihakk` (Echo, inside the pool) | Ibn Taymiyya (351) | reads each class by agreement with three retained, audited particulars |
| `LM0345.canon` | `Canon` (Echo) | Araniko (345) | draws a reborn unit from the per-input mean and spread of its layer's survivors |
| `NAS.pool` | `PoolHead` (Echo) | the search | pools samanvaya's and mihakk's distributions, mihakk holding at most 0.3 of the vote |
| `LM0328.couple` | `Gate` | Nasir al-Din al-Tusi (328) | gates a part by the kind of change the context bus declares |

**The couple.** The couple learner is base15 with three gates. The body anchor and `Recenter` act only within
100,000 examples of a change of the inputs declared by the context bus. `Hadiqa` acts only outside those windows. A
closed part is exactly the learner without it. So on input-permuted MNIST the couple learner *is* base15, bit for
bit. On the label-permuted streams it is base15 without the two input-side parts and with `Hadiqa`.

**The core.** Echo is the couple learner with Marie de France's `MCore`. Each unit of the two upper layers keeps a
running utility (activity times outgoing weight). At each declared change of the inputs, the better half of each
layer becomes the core and learns at 0.2 of the step for 3,000 examples while the rest learns at full speed. It waits
for a change of the inputs, so on the label-permuted streams base16 is the couple learner, bit for bit.

**The pair.** base17 is base16 with an opening part, Duns Scotus' `Univocal`, two holding parts,
Aquinas' `Habitus` and John the Blind's `Reins`, and Ibn al-Nafis' `Transit` wrapped around the top layer. All four
are gated `input` without the stream's start: they open at the first declared change of the inputs. A pixel task
(5,000 examples) is shorter than the gate's window, so on input-permuted MNIST they then act on every example; on the
label-permuted streams they stay shut and base17 is base16, bit for bit.

**The read-out.** Echo (the search's base18) is base17 with univocal turned 0.5 and two units behind the `named`
gate, which opens on the plateau of a naming: never within 100,000 examples of a declared change of the inputs (so
never on input-permuted streams), and not in the opening after a declared relabelling (a tenth of the measured spacing
between relabellings; 250 examples before two are known). Ibn Taymiyya's `Mihakk` keeps three retained top-layer
states per class with a reliability each and reads a class by their reliability-weighted direction; every example
audits its class's witnesses, so after a renaming the old ones give way. It is pooled with samanvaya as
distributions (`PoolHead`, share at most 0.3); each path learns from its own cross-entropy, so the host read-out
learns as it would without the mind. Araniko's `Canon` draws each unit that continual backprop rebirths from the
survivors of its layer.

**Known issue: canon is not gated.** The gate passes a unit's reset to every part as bookkeeping, and canon's whole
action is in that hook, so canon acts on every stream whatever its gate (99 rebirths in the first 60,000 examples of
input-permuted MNIST). The package reproduces the search engine, so it keeps this behaviour. It costs the long-task
protocol (60,000 examples per task) 0.003 online and 0.005 held-out; on EMNIST canon is neutral (without it,
−0.0004 ± 0.0010). The search's next host drops canon or fixes the gate.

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
L = build('echo', n_class=st.n_class, seed=0)       # or 'base17', 'base16', 'couple', 'base15'
res = run(L, st, steps=100000, report_every=25000)
print(res['accuracy'], res['late'])
```

```bash
python scripts/run_protocol.py --protocol elabel --seed 0 --steps 5000000      # FADE's horizon
python scripts/run_protocol.py --protocol perm --seed 0 --steps 10000000 --variant base15
```

**Data.** Put the original gzipped IDX files in `./data` or point `$ECHO_DATA` at them:

- MNIST: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`
- EMNIST balanced: `emnist-balanced-train-images-idx3-ubyte.gz`, `emnist-balanced-train-labels-idx1-ubyte.gz`, or NIST's `gzip.zip`

Nothing is downloaded by the code.

**Time.** One example takes about 0.5 to 2.5 ms on one core, so 10M steps take two to seven hours depending on the
stream and load. Run one process per core. On input-permuted MNIST, where the pair is open, base17 runs at 390–490
steps/s against about 650 for a learner without it (same batch of runs); Echo is about 12% slower than base17 there
and a quarter to a third slower on the label-permuted streams, where the read-out audits its witnesses. A step costs
five to eight times a plain MLP of the same size, and Echo keeps about 0.7M numbers of state (anchors, importances,
witnesses, running statistics) beside its parameters.

## What the tests check

`tests/test_correctness.py` needs no data; it builds synthetic MNIST-shaped streams. It checks:

- **Gradients.** The analytic gradient of every trained array (27 in Echo, with the pooled read-out open) agrees with
  central finite differences in float64, at initialisation and after training, for base15 and Echo, and for base17
  and Echo past the first declared change of the inputs, where the pair and transit act (worst gap about 4e-5).
- **Determinism and size.** The same seed gives an identical run. Parameter counts are 98,409 and 105,180 for Echo
  (the pool's share and mihakk's scale and biases), 98,397 and 105,131 for base15 to base17.
- **Learning.** A label-permuted synthetic stream is learned far above chance. With shuffled labels, accuracy stays
  at chance.
- **Mutants.** A sign-flipped update, a zero step and one zeroed gradient are each caught.
- **The gate.** Within the first 100,000 examples of a stream whose inputs never change, base17 equals base15 to
  the bit. A short-window negative control must differ.
- **Waiting for an input change.** Where the inputs never change, base16 and base17 equal the couple learner to the
  bit, and `mcore`, the pair and transit never act. On an input-permuted stream base16 equals the couple learner, and
  base17 equals base16, until the first declared change; then they act.
- **The named gate.** Echo's pooled read-out stays shut on an input-permuted stream and retains no witness; on a
  label-permuted stream (with a shortened start-up window) it opens on the plateaus and shuts in each opening, and
  canon rebirths units.
- **Unit keywords.** Every unit has one unique keyword that matches its mind number, and the registry resolves it.

`tests/test_reference.py` runs when MNIST is present. It checks three things:

- On input-permuted MNIST the couple learner is base15 bit for bit, with the gates open 100% and 0% of the time;
  base16, base17 and Echo differ there, with the core held, the pair open and Echo's read-out shut.
- On label-permuted MNIST base16 and base17 are the couple learner bit for bit.
- Short runs of the five learners match `reference/reference.json` within a tolerance.

**Verification against the search engine.** On one machine (Python 3.13, NumPy 2.5.3), this package and the
search's own engine gave identical losses on every example of 150,000-step runs of base15, the couple learner,
base16, base17 and Echo, on input- and label-permuted MNIST (seed 0; Echo against the day-20 engine, with its named
read-out open for 30% of the label run; base17 against the day-19 engine and unchanged under the day-20 one). The record is in `reference/engine_identity.json`. Across machines, floating-point
differences grow on input-permuted streams, so expect agreement to about 1e-3 there and 1e-4 on label streams.

## Citation

```bibtex
@article{vivancos2026lostmindsEcho,
  title   = {Lost Minds, Lasting Plasticity: Evolving a Streaming Continual Learner from a Library of Historical Mind Models},
  author  = {Vivancos, David},
  journal = {ResearchGate preprint},
  year    = {2026},
  url     = {https://www.researchgate.net/publication/418798663_Lost_Minds_Lasting_Plasticity_Evolving_a_Streaming_Continual_Learner_from_a_Library_of_Historical_Mind_Models}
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
