<div align="center">

# 🪰 FlyCipher

### A fruit-fly-inspired neural research framework for classical cryptanalysis

**Exploring whether connectome-informed neural computation can learn to recognize and recover hidden structure in classical ciphers.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-macOS-lightgrey?logo=apple)](https://www.apple.com/macos/)
[![Research](https://img.shields.io/badge/Project-Experimental-orange)](#research-status)
[![Connectome](https://img.shields.io/badge/Neural%20Data-FlyWire-purple)](https://flywire.ai/)
[![License](https://img.shields.io/badge/License-Not%20yet%20specified-lightgrey)](#license)

[Repository](https://github.com/harry37725/FlyCipher) · [Issues](https://github.com/harry37725/FlyCipher/issues) · [FlyWire](https://flywire.ai/)

</div>

---

## Overview

FlyCipher is an experimental computational neuroscience and cryptanalysis project inspired by the neural architecture of the fruit fly (*Drosophila melanogaster*).

The central research question is:

> Can a learning system inspired by the fruit fly's neural circuitry discover useful representations and solve classical cipher problems with little or no target-specific support?

Rather than treating cryptanalysis solely as a conventional search or language-modeling problem, FlyCipher investigates a different direction: using structural ideas from the fruit fly brain, particularly the Mushroom Body learning system, to build computational mechanisms for representation, association, learning, and prediction.

The project combines:

- FlyWire connectome data and neuron annotations.
- Mushroom Body-inspired computational structures.
- Kenyon Cell (KC), Mushroom Body Output Neuron (MBON), Dopaminergic Neuron (DAN), and Mushroom Body Input Neuron (MBIN) populations.
- Classical cipher benchmarks and episodic evaluation.
- Training, ablation, diagnostics, and candidate-forensics experiments.
- A desktop-based Cipher Studio for inspecting experiments and predictions.

**FlyCipher is an ongoing research experiment.** Its computational architecture is inspired by biological circuitry; it is not a complete biological simulation of the fruit fly brain.

## The central idea

Traditional classical cryptanalysis systems commonly rely on explicit cipher-specific algorithms, heuristic search, language statistics, or combinations of these methods.

FlyCipher investigates whether a different kind of system can learn useful structure from experience.

The broad idea is to:

1. Represent encrypted input as a structured sequence.
2. Transform the input into neural-inspired representations.
3. Process those representations through a Mushroom Body-inspired network.
4. Explore the contribution of output and modulatory populations.
5. Learn from training episodes.
6. Generate predictions without exposing target query labels during the prediction phase.
7. Evaluate predictions against independently held-out truth.

The long-term ambition is to build a system capable of adapting to unfamiliar classical cipher families rather than simply memorizing known examples.

---

## Architecture

![FlyCipher research architecture](docs/assets/flycipher-architecture.svg)

### Biological inspiration

The fruit fly Mushroom Body is a major learning-related structure involved in associative learning.

FlyCipher uses the following biological populations as inspiration:

| Population | Biological role | Computational research role |
|---|---|---|
| Kenyon Cells (KC) | Sparse sensory representations | Input representation and feature activity |
| Mushroom Body Output Neurons (MBON) | Integrate Mushroom Body output | Candidate evaluation and output signals |
| Dopaminergic Neurons (DAN) | Reinforcement-related modulation | Learning and modulatory signals |
| Mushroom Body Input Neurons (MBIN) | Input and modulatory pathways | Input modulation and circuit organization |

These are conceptual mappings. A computational component should not be assumed to reproduce the full physiological function of its biological counterpart.

### Connectome-informed design

The project uses FlyWire-derived data to investigate the structural organization of neural connectivity.

The repository includes work with:

- Proofread neuronal connectivity.
- Neuron root identifiers.
- Neuropil-level connectivity.
- Neuron population annotations.
- Mushroom Body connectivity and derived graph representations.

The initial FlyWire analysis identified these annotated populations:

| Population | Annotated neurons |
|---|---:|
| KC | 5,177 |
| MBON | 96 |
| DAN | 331 |
| MBIN | 4 |
| **Total selected neurons** | **5,608** |

The extracted connectivity dataset contained approximately 16.85 million connection records.

These figures describe the dataset and extraction work, not the number of neurons actively simulated in every experiment.

---

## Learning and evaluation pipeline

![FlyCipher learning pipeline](docs/assets/learning-pipeline.svg)

The experimental workflow separates learning, prediction, and evaluation.

### 1. Input representation

Ciphertext is transformed into representations suitable for the computational model.

### 2. Neural-inspired processing

The model explores activity and connectivity inspired by the Mushroom Body architecture.

### 3. Candidate evaluation

Candidate interpretations are processed and compared using learned computational signals.

### 4. Learning and modulation

Training experiments investigate how learning signals and modulatory components affect model behavior.

### 5. Prediction

The system generates candidate plaintext predictions.

### 6. Independent evaluation

Predictions are compared with held-out ground truth after prediction has been completed.

This separation is particularly important for experiments claiming zero target-specific support. A prediction made before target labels are opened must be distinguished from a prediction made after target-specific information has become available.

---

## Cryptanalysis research roadmap

FlyCipher is designed around progressively more challenging classical cryptanalysis problems.

| Level | Cipher family | Research objective |
|---|---|---|
| 1 | Caesar, ROT13, Atbash | Basic substitution and transformation recognition |
| 2 | Monoalphabetic substitution, affine | More general substitution structures |
| 3 | Vigenère, Beaufort | Polyalphabetic transformations |
| 4 | Transposition, columnar transposition | Positional rearrangement |
| 5 | Playfair, Hill | Digraph and matrix-based transformations |
| 6 | Custom and unknown classical ciphers | Research into unfamiliar cipher structures |

This table represents the intended research progression, not a claim that all six levels have been solved.

The most ambitious objective is Level 6: discovering and recovering transformations that are not explicitly identified in advance.

---

## 🏆 Final Research Achievement

<div align="center">

# 98.591%

### CHARACTER ACCURACY — ZERO TARGET-SUPPORT

**Final evaluated pipeline: MB-4.2.1**

| Evaluation metric | Result |
|:---|---:|
| Target-specific support | **0%** |
| Character accuracy | **98.591%** |
| Mapping accuracy | **79.888%** |
| Exact plaintext recovery | 0/10 |
| Exact key recovery | 0/10 |
| Validation episodes | 10 |

</div>

The final MB-4.2.1 consensus evaluation achieved 98.591% character
accuracy without using any target-specific support examples.

The underlying selected MB-4.2 model achieved 98.410%. The subsequent
MB-4.2.1 candidate-consensus forensic evaluation increased the measured
character accuracy to 98.591%.

**Zero support means zero target-specific support examples.** It does
not mean the system had no prior training, learned language information,
or previously acquired knowledge.

The evaluation protocol kept target query labels closed during
prediction and opened them only after frozen predictions were produced.

The experiment achieved very high character-level accuracy, but did
not achieve exact plaintext or key recovery in the 10 validation
episodes. This distinction is essential when interpreting the result.

---

## Experimental results and accuracy

FlyCipher has progressed through multiple generations of experiments.
The results below distinguish training accuracy, representation diagnostics,
episodic cryptanalysis, and exact plaintext recovery. These metrics are not
interchangeable.

### 1. Experimental progression

| Experiment | Character accuracy | Additional measurements |
|---|---:|---|
| V1.1 | 9.00% | Training loss: 3.6052 → 25.1407 |
| V1.2 | 21.50% | Training loss: 3.1589 → 2.5993 |
| V3 MB-1.5 KC | 29.77% | Macro accuracy: 28.17% |
| V3 MB-1.5 MBON | 11.63% | Macro accuracy: 12.92% |
| V3 MB-1.5 majority baseline | 15.81% | Majority-class comparison |
| MB-2.8 baseline | 97.82% | Unseen character: 86.90%; unseen mapping: 60.90% |
| MB-2.8 best refinement | 97.83% | Unseen character: 86.91%; unseen mapping: 61.00% |
| MB-5.0 validation | 9.965% | Exact recoveries: 0/10 |

### 2. MB-1.5: Neural representation diagnostic

The MB-1.5 experiment compared the usefulness of KC and MBON
representations for predicting ciphertext-symbol identity.

| Representation | Accuracy | Macro accuracy |
|---|---:|---:|
| Majority baseline | 15.81% | — |
| KC | 29.77% | 28.17% |
| MBON | 11.63% | 12.92% |

KC exceeded the majority baseline by 13.96 percentage points.
KC exceeded MBON by 18.14 percentage points.

**Interpretation:** This experiment provides evidence that the KC
representation contained useful information for ciphertext-symbol
classification. It was not a plaintext decryption experiment and must
not be reported as cryptanalysis accuracy.

The measured episode contained 722 positions and 38 ciphertext symbols,
with 507 training positions and 215 test positions. The split was a
random stratified position split, so this result should not be interpreted
as a fully independent cipher-instance generalization test.

### 3. MB-2.8: Episodic cryptanalysis

MB-2.8 was evaluated across 60 training episodes.

| Metric | Baseline | Best refinement |
|---|---:|---:|
| Character accuracy | 97.82% | 97.83% |
| Unseen-character accuracy | 86.90% | 86.91% |
| Unseen-mapping accuracy | 60.90% | 61.00% |
| Exact plaintext recovery | 0/60 | 0/60 |
| Exact query mapping | 0/60 | 0/60 |
| Bijection validity | 60/60 | 60/60 |

The refinement methods included confidence-selective, punctuation-targeted,
and combined refinement.

The best refinement produced only a 0.01 percentage-point improvement
in overall character accuracy over the baseline.

**Key finding:** High character accuracy did not translate into exact
plaintext recovery. This is an important limitation and a central
reason to report exact recovery separately.

### 4. MB-5.0: Validation result

The recorded MB-5.0 validation result was:

- Character accuracy: 9.965%.
- Exact plaintext recoveries: 0/10.

This result demonstrates that a more biologically inspired architecture
does not automatically outperform simpler approaches. Neural architecture
and learning mechanisms require rigorous validation.

### 5. Zero-target-support research

A major FlyCipher objective is prediction with zero target-specific
plaintext support.

The intended evaluation protocol is:

1. Generate predictions without opening target query labels.
2. Freeze and save predictions.
3. Open the target truth only after prediction is complete.
4. Calculate character accuracy and exact plaintext recovery.
5. Report the number of episodes and the support condition.

A later experiment was reported by the project author to achieve
approximately 98% accuracy under a 0% target-support condition.
Its exact percentage, episode count, and exact-recovery count must be
taken from the corresponding final experiment output before being
published as a verified numerical result.

Zero target support does not necessarily mean zero prior information:
training data, language statistics, pretrained components, and other
learned information must also be documented.

### 6. What the numbers mean

| Metric | Definition |
|---|---|
| Character accuracy | Correctly predicted characters divided by evaluated characters |
| Macro accuracy | Average accuracy across classes, giving each class equal weight |
| Unseen-character accuracy | Accuracy on character cases not represented in the relevant training subset |
| Unseen-mapping accuracy | Accuracy on mappings not observed in the relevant training subset |
| Exact plaintext recovery | Number of complete messages recovered perfectly |
| Zero-target-support accuracy | Accuracy when no target-specific support examples are provided |
| Bijection validity | Whether a predicted substitution mapping satisfies one-to-one mapping constraints |

A model can achieve high character accuracy while failing to recover
an entire message exactly. Therefore, exact recovery is an essential
cryptanalysis metric.

### 7. Biological contribution and limitations

FlyCipher uses measured FlyWire KC-to-MBON connectivity as a structural
source for parts of its architecture. Other mechanisms, including
KC activity, APL competition, plasticity, recurrent decoding, and DAN
modulation, have been computationally simulated in the relevant
experiments rather than directly measured as biological activity.

Consequently, a model's accuracy must not automatically be attributed
to the complete fruit fly neural network.

Future experiments should isolate the contribution of:
- Connectome-derived connectivity.
- KC representations.
- MBON output computation.
- DAN-mediated modulation.
- APL-like competition.
- Plasticity and recurrent decoding.

### 8. Research conclusion

The experiments show both promising results and important limitations:

- Neural representations can contain useful information for
  ciphertext-symbol classification.
- High character accuracy does not guarantee exact decryption.
- Refinement methods may produce only marginal gains.
- More biologically inspired complexity does not guarantee better
  performance.
- Zero-target-support performance requires strict label isolation.
- Connectome-derived structure and simulated biological mechanisms
  must be evaluated separately.

FlyCipher's research objective remains the development of a system
that can generalize across unfamiliar classical cipher structures,
with transparent evaluation and measurable biological contribution.

## Repository structure

```text
FlyCipher/
│
├── annotations/
│   └── neuron_annotations.tsv
│
├── apps/
│   ├── flycipher_studio/
│   │   ├── README.md
│   │   ├── flycipher_studio.py
│   │   └── flycipher_studio_v2.py
│   └── inspect_flywire_synapses.py
│
├── data/
│   ├── benchmark_corpus/
│   ├── benchmark_long/
│   ├── language/
│   ├── training_corpus/
│   ├── training_corpus_ascii_v3/
│   ├── flycipher_v2/
│   ├── flycipher_v3/
│   └── mushroom_body/
│
├── docs/
│   └── assets/
│       ├── flycipher-architecture.svg
│       └── learning-pipeline.svg
│
├── examples/
│   ├── cipher.txt
│   ├── plain.txt
│   └── substitution_cipher.txt
│
├── src/
│   └── Research scripts, model implementations,
│       data processing, evaluation and diagnostics
│
├── download_flywire.sh
├── requirements.txt
└── README.md
```

The repository also contains experiment-specific scripts and historical iterations under `src/` and experiment artifacts under `data/`.

---

## Installation

### Requirements

- Python 3.10 or later.
- Git.
- macOS, Linux, or another compatible Python environment.
- Sufficient RAM and storage for the selected dataset and experiment.
- Additional system dependencies may be required by individual applications.

Large connectome datasets and neural experiments can require substantial memory and disk space.

### 1. Clone the repository

```bash
git clone https://github.com/harry37725/FlyCipher.git
cd FlyCipher
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify the environment

```bash
python --version
pip list
```

---

## FlyWire dataset

FlyCipher uses FlyWire-derived data for connectome exploration and neural architecture research.

The repository includes a download script:

```bash
chmod +x download_flywire.sh
./download_flywire.sh
```

The script downloads the following files:

- `flywire_synapses_783.feather`
- `proofread_connections_783.feather`
- `proofread_root_ids_783.npy`
- `per_neuron_neuropil_count_pre_783.feather`
- `per_neuron_neuropil_count_post_783.feather`

The download script retrieves files from the associated Zenodo record:

[FlyWire dataset — Zenodo record 10676866](https://zenodo.org/records/10676866)

**Storage note:** The full raw synapse dataset is large. Ensure that adequate disk space is available before downloading it.

The raw FlyWire files are not included in the Git repository. The project keeps its derived research datasets and annotations separately.

---

## Running FlyCipher Studio

FlyCipher includes a desktop application for experiment inspection.

The application is located in:

```text
apps/flycipher_studio/
```

Available application files include:

```text
flycipher_studio.py
flycipher_studio_v2.py
```

The Studio is intended to provide an interactive environment for examining cryptanalysis experiments, including:

- Ciphertext and plaintext inspection.
- Predicted versus ground-truth comparison.
- Character-level correctness highlighting.
- Episode-level and aggregate metrics.
- KC and MBON activity inspection.
- Experiment and candidate analysis.

To inspect the application-specific setup instructions:

```bash
cat apps/flycipher_studio/README.md
```

The exact launch command and dependencies should follow the version of Studio being used.

---

## Reproducible research

A central principle of FlyCipher is that model performance must be evaluated without accidentally exposing information that would not be available in a real prediction setting.

For a valid zero-support experiment:

1. Separate training, validation, and test data.
2. Keep target query labels inaccessible during prediction.
3. Generate predictions before opening the query truth.
4. Record the model version and configuration.
5. Evaluate predictions against the independently held-out truth.
6. Record character accuracy and exact recovery separately.
7. Compare against appropriate non-neural baselines.
8. Run ablations to establish which components contribute to performance.

Results should include the dataset version, random seeds, training configuration, support conditions, and evaluation protocol.

A zero-support score should never be described as zero-information performance unless all other sources of target-specific information have also been controlled.

---

## Research limitations

FlyCipher is an experimental research project and has several important limitations.

**Biological fidelity**

The computational architecture is inspired by fruit-fly neural circuitry. It should not be interpreted as a complete or physiologically accurate simulation of the fruit fly brain.

**Generalization**

Performance on a particular cipher distribution does not automatically imply performance on unfamiliar cipher families.

**Evaluation leakage**

Language corpora, benchmark construction, annotations, and training/test separation can affect the validity of reported results. These must be controlled carefully.

**Exact recovery**

Character-level accuracy alone is insufficient to establish successful cryptanalysis. Exact recovery and generalization are also necessary.

**Computational cost**

Large connectome datasets and model-training experiments can require significant memory, storage, and processing time.

---

## Future research directions

The long-term research direction includes:

- More biologically informed KC-to-MBON learning mechanisms.
- Better investigation of DAN-mediated learning and modulation.
- Improved use of connectome topology.
- More rigorous comparisons between frozen and trainable models.
- Stronger out-of-distribution evaluation.
- Improved confidence calibration.
- Generalization across cipher families.
- Unknown-cipher discovery and structural inference.
- More comprehensive zero-support experiments.
- Scalable and reproducible training workflows.

The ultimate ambition is to investigate whether a neural architecture inspired by biological learning can discover cryptographic structure rather than relying exclusively on manually specified cipher rules.

---

## Contributing

Contributions, research discussions, bug reports, and experimental ideas are welcome.

Suggested contribution areas:

- Neural circuit modeling.
- Connectome analysis.
- Classical cryptanalysis.
- Benchmark design.
- Training and evaluation methodology.
- Performance optimization.
- Visualization and experiment inspection.

For substantial changes, please open an issue before submitting a pull request.

---

## Data provenance and attribution

FlyCipher uses FlyWire-derived connectome data and associated annotations.

Researchers using this repository should consult the original dataset record and applicable data-use conditions:

- [FlyWire](https://flywire.ai/)
- [FlyWire dataset on Zenodo](https://zenodo.org/records/10676866)

The repository also contains language corpora, benchmark examples, annotations, and derived experimental artifacts. Their original sources and licensing conditions should be checked before redistribution or reuse.

---

## License

A project license has not yet been specified.

Until a license is added, do not assume that the source code, annotations, datasets, or third-party materials are freely reusable. These materials may also have different licensing and attribution requirements.

---

<div align="center">

## The experiment is the beginning.

**Can a fruit-fly-inspired learning system discover the structure hidden inside an unknown cipher?**

That is the question FlyCipher is built to investigate.

[Explore FlyCipher on GitHub](https://github.com/harry37725/FlyCipher)

</div>
