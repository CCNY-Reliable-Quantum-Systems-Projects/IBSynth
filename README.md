# IBSynth

IBSynth is a quantum-circuit re-synthesis workflow that combines iterative
block synthesis with learned block-selection policies.

## Install

```bash
pip install -e .
```

## Running a method

[`example_run.py`](example_run.py) runs any of the five methods on a single
circuit:

```bash
python example_run.py path/to/circuit.qasm ibml
```

Available methods are `qsearch`, `iterative`, `pam`, `ibsynth`, and `ibml`.
Pass `--out` to write the optimized circuit to a file.

## Circuits

The circuit sets used in the evaluation are archived under
[`circuits/`](circuits/):

| Archive | Contents |
| --- | --- |
| `benchmark_circuits.tar.gz` | 27 all-to-all benchmark inputs |
| `qiskit_opt_model.tar.gz` | 19 heavy-hex mapped inputs, transpiled at Qiskit optimization level 0 |
| `training_circuits.tar.gz` | 97 classifier training circuits, excluding every benchmark circuit |
| `esp_circuits.tar.gz` | 53 optimized circuits, one directory per method, used for the ESP comparison |

Extract one before running:

```bash
tar -xzf circuits/benchmark_circuits.tar.gz -C circuits/
```

## Models

[`models/`](models/) holds the trained weights behind the reported IB-ML
results: the unitary autoencoder, the block classifier, and the classifier's
feature scaler. `example_run.py` loads all three by default.

## Hardware access

The IBM Quantum backends are read through `qiskit-ibm-runtime`, which takes
credentials from the environment. Copy [`.env.example`](.env.example) and set
`QISKIT_IBM_TOKEN` and `QISKIT_IBM_INSTANCE` to use them.
