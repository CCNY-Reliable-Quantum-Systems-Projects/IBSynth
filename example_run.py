"""Minimal examples of running each synthesis method on one circuit."""

import argparse
import time
from pathlib import Path

import joblib
import torch

from bqskit.compiler import Compiler
from bqskit.compiler.compile import build_seqpam_mapping_optimization_workflow
from bqskit.ir import Circuit
from bqskit.passes import (
    ForEachBlockPass,
    IfThenElsePass,
    NOOPPass,
    QSearchSynthesisPass,
    QuickPartitioner,
    SetModelPass,
    SetRandomSeedPass,
    UnfoldPass,
    WidthPredicate,
)
from bqskit.compiler.machine import MachineModel

from IBSynth.interblock.core import interblock, interblock_ml
from IBSynth.interblock.inclusion import inclusion_all
from IBSynth.ml.NNforeach import NNForEachBlockPass
from IBSynth.ml.autoencoder import UnitaryAutoencoder
from IBSynth.ml.decision import BinaryClassifier
from IBSynth.utils.benchmarking import count_large_gates

ROOT = Path(__file__).resolve().parent

AE_WEIGHTS = ROOT / "models" / "autoencoder" / "unitary_autoencoder copy.pth"
CLF_WEIGHTS = ROOT / "models" / "classifier" / "binary_classifier1.pth"
CLF_SCALER = ROOT / "models" / "classifier" / "binary_classifier1.joblib"

AE_LATENT_DIM = 32
AE_HIDDEN_DIMS = [1024, 512, 256]
CLF_HIDDEN_DIMS = [256, 128, 128, 64, 64, 32, 16, 8, 4]
OTHER_FEATURES_DIM = 1

SYNTH_THRESHOLD = 1e-8
ERROR_BOUND = 1e-5
MAX_PASSES = 15

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def block_workflow(seed=0):
    return [
        SetRandomSeedPass(seed),
        ForEachBlockPass(
            [
                IfThenElsePass(
                    WidthPredicate(2),
                    NOOPPass(),
                    QSearchSynthesisPass(success_threshold=SYNTH_THRESHOLD),
                )
            ],
            replace_filter="less-than-multi",
        ),
    ]


def accumulate(error1, error2):
    return 1 - ((1 - error1) * (1 - error2))


def load_classifier():
    autoencoder = UnitaryAutoencoder(
        num_qubits=3,
        latent_dim=AE_LATENT_DIM,
        nerf_dim=4,
        hidden_dims=AE_HIDDEN_DIMS,
        dropout=0.1,
    )
    autoencoder.load_state_dict(torch.load(AE_WEIGHTS, map_location=DEVICE))

    classifier = BinaryClassifier(
        input_dim=AE_LATENT_DIM + OTHER_FEATURES_DIM,
        hidden_dims=CLF_HIDDEN_DIMS,
    ).to(DEVICE)
    classifier.load_state_dict(torch.load(CLF_WEIGHTS, map_location=DEVICE))

    return autoencoder, classifier, joblib.load(CLF_SCALER)


def run_qsearch(circuit):
    """Single pass of QSearch over every partition block."""
    with Compiler() as compiler:
        parted = compiler.compile(circuit, [QuickPartitioner()])
        result, data = compiler.compile(
            parted, block_workflow() + [UnfoldPass()], request_data=True
        )
    return result, data.error


def run_iterative(circuit):
    """Re-partition and re-synthesise until the error budget or improvement stalls."""
    with Compiler() as compiler:
        current = compiler.compile(circuit, [QuickPartitioner()])
        total_error = 0.0
        best = count_large_gates(circuit)

        for i in range(MAX_PASSES):
            result, data = compiler.compile(
                current, block_workflow(seed=i) + [UnfoldPass()], request_data=True
            )
            total_error = accumulate(total_error, data.error)
            count = count_large_gates(result)
            print(f"  pass {i}: {count} two-qubit gates, error {total_error:.3e}")

            if total_error > ERROR_BOUND or best - count < best * 0.01:
                break

            best = count
            current = compiler.compile(result, [QuickPartitioner()])

    return result, total_error


def run_pam(circuit):
    """PAM mapping and optimization workflow."""
    model = MachineModel(circuit.num_qudits, gate_set=circuit.gate_set)
    workflow = build_seqpam_mapping_optimization_workflow(
        optimization_level=1, error_sim_size=3
    )
    with Compiler() as compiler:
        result, data = compiler.compile(
            circuit, [SetModelPass(model), workflow, UnfoldPass()], request_data=True
        )
    return result, data.error


def run_ibsynth(circuit):
    """InterBlock synthesis across block boundaries."""
    with Compiler() as compiler:
        current = compiler.compile(circuit, [QuickPartitioner()])
        total_error = 0.0

        for i in range(MAX_PASSES):
            result, error, points, num_interblocks, stop = interblock(
                parted_circuit=current,
                inclusion_function=inclusion_all,
                compiler=compiler,
                return_error=True,
                workflow=block_workflow(),
                current_error=total_error,
                error_bound=ERROR_BOUND,
            )
            total_error = accumulate(total_error, error)
            print(
                f"  pass {i}: {count_large_gates(result)} two-qubit gates, "
                f"{num_interblocks} inter-blocks, error {total_error:.3e}"
            )

            if stop or total_error > ERROR_BOUND:
                break

            result.unfold_all()
            current = compiler.compile(result, [QuickPartitioner()])

    return result, total_error


def run_ibml(circuit):
    """InterBlock synthesis with the learned block-selection classifier."""
    autoencoder, classifier, scaler = load_classifier()
    workflow = [
        SetRandomSeedPass(0),
        NNForEachBlockPass(
            [
                IfThenElsePass(
                    WidthPredicate(2),
                    NOOPPass(),
                    QSearchSynthesisPass(success_threshold=SYNTH_THRESHOLD),
                )
            ],
            model=classifier,
            autoencoder=autoencoder,
            scaler=scaler,
            replace_filter="less-than-multi",
        ),
    ]

    with Compiler() as compiler:
        current = compiler.compile(circuit, [QuickPartitioner()])
        total_error = 0.0

        for i in range(MAX_PASSES):
            result, error, points, num_interblocks, stop = interblock_ml(
                parted_circuit=current,
                inclusion_function=inclusion_all,
                workflow=workflow,
                return_error=True,
                current_error=total_error,
                error_bound=ERROR_BOUND,
            )
            total_error = accumulate(total_error, error)
            print(
                f"  pass {i}: {count_large_gates(result)} two-qubit gates, "
                f"{num_interblocks} inter-blocks, error {total_error:.3e}"
            )

            if stop or total_error > ERROR_BOUND:
                break

            result.unfold_all()
            current = compiler.compile(result, [QuickPartitioner()])

    return result, total_error


METHODS = {
    "qsearch": run_qsearch,
    "iterative": run_iterative,
    "pam": run_pam,
    "ibsynth": run_ibsynth,
    "ibml": run_ibml,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path, help="path to an input .qasm file")
    parser.add_argument("method", choices=sorted(METHODS), help="method to run")
    parser.add_argument("--out", type=Path, help="write the optimized circuit here")
    args = parser.parse_args()

    circuit = Circuit.from_file(str(args.circuit))
    original = count_large_gates(circuit)
    print(f"{args.circuit.name}: {original} two-qubit gates, {circuit.num_qudits} qubits")

    start = time.time()
    result, error = METHODS[args.method](circuit)
    elapsed = time.time() - start

    final = count_large_gates(result)
    reduction = 100 * (original - final) / original if original else 0.0
    print(
        f"{args.method}: {original} -> {final} two-qubit gates "
        f"({reduction:.2f}% reduction), error {error:.3e}, {elapsed:.1f}s"
    )

    if args.out:
        result.save(str(args.out))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
