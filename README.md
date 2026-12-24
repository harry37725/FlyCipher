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

## Experimental results and scientific interpretation

FlyCipher has undergone multiple experimental iterations, including:

- Classical cipher baselines.
- Mushroom Body connectivity extraction.
- Neural population and compartment analysis.
- Episodic evaluation.
- Training and ablation experiments.
- Zero-support prediction experiments.
- Candidate forensics and confidence analysis.
- FlyWire-informed meta-learning experiments.

### Reported zero-support experiment

A previously reported experimental result reached approximately **98.68% character-level accuracy** under a zero-target-support evaluation condition.

Important qualifications:

- Zero target support means no target-specific support examples were used for that prediction condition.
- Character-level accuracy is not equivalent to complete plaintext recovery.
- The reported experiment did not establish perfect exact-message recovery.
- The result does not establish that the complete biological fruit fly neural network was responsible for the prediction.
- It does not establish generalization to every unknown cipher family.

The project treats these results as experimental evidence to investigate, not proof that the research objective has been achieved.

### Metrics that matter

Future results should report multiple independent metrics:

| Metric | What it measures |
|---|---|
| Character accuracy | Percentage of correctly predicted characters |
| Exact recovery | Percentage of entire messages recovered perfectly |
| Zero-support accuracy | Performance without target-specific support |
| Support sensitivity | Change in performance as support is introduced |
| Generalization | Performance on unseen cipher instances or families |
| Calibration | Whether confidence reflects actual correctness |
| Ablation gain | Contribution of individual neural components |

A high character-level score can still hide substantial errors in complete-message recovery. Both should be reported.

---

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
