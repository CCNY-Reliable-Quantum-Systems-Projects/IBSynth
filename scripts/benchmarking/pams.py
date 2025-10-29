import glob
import os
import datetime
import time
import pandas as pd

from itertools import combinations

from bqskit.ir import Circuit
from bqskit.ir.gates import CNOTGate, SXGate, XGate, RZGate
from bqskit.compiler import Compiler, MachineModel
from bqskit.compiler.compile import build_seqpam_mapping_optimization_workflow
from bqskit.passes import UnfoldPass, SetModelPass

from IBSynth.utils.benchmarking import count_large_gates


def build_all_to_all_model(
    num_qudits: int = 127, gate_set=[CNOTGate(), SXGate(), XGate(), RZGate()]
) -> MachineModel:

    coupling_map = [comb for comb in combinations(range(num_qudits), 2)]
    print(coupling_map)
    model = MachineModel(num_qudits, coupling_map, gate_set)

    return model


from bqskit.utils.typing import is_integer
from bqskit.compiler.workflow import Workflow
from bqskit.passes import (
    QSearchSynthesisPass,
    LEAPSynthesisPass,
    LogErrorPass,
    IfThenElsePass,
    NotPredicate,
    ExtractMeasurements,
    ExtractModelConnectivityPass,
    PAMRoutingPass,
    PAMLayoutPass,
    LogPass,
    NOOPPass,
    RestoreModelConnectivityPass,
    EmbedAllPermutationsPass,
    WidthPredicate,
    QuickPartitioner,
    ForEachBlockPass,
    SubtopologySelectionPass,
    PAMVerificationSequence,
    ApplyPlacement,
)
from bqskit.compiler.compile import get_instantiate_options
from bqskit.compiler.basepass import BasePass
def build_seqpam_mapping_optimization_workflow(
    optimization_level: int = 4,
    synthesis_epsilon: float = 1e-8,
    num_layout_passes: int = 3,
    block_size: int = 3,
    error_sim_size: int | None = None,
) -> Workflow:
    """
    Build a Sequential-Permutation-Aware Mapping and Optimizing Workflow.

    Note:
        - This workflow assumes that SetModelPass will be run earlier in the
          full workflow and doesn't add it in here.

        - This will apply the placement found during the workflow. The
        resulting circuit will be physically mapped.

    Args:
        optimization_level (int): The optimization level. See :func:`compile`
            for more information.

        synthesis_epsilon (float): The maximum distance between target
            and circuit unitary allowed to declare successful synthesis.
            Set to 0 for exact synthesis. (Default: 1e-8)

        num_layout_passes (int): The number of layout forward and backward
            passes to run. See :class:`PamLayoutPass` for more information.
            (Default: 3)

        block_size (int): The size of the blocks to partition into.
            Warning, the number of permutation evaluated increases
            factorially and the difficulty of each permutation increases
            exponentially with this. (Default: 3)

        error_sim_size (int | None): The size of the blocks to simulate
            errors on. If None, then no error analysis is performed.
            (Default: None)

    Raises:
        ValueError: If block_size < 2.

        ValueError: If error_sim_size < block_size.
    """
    if not is_integer(block_size):
        raise TypeError(
            f'Expected block_size to be int, got {type(block_size)}.',
        )

    if block_size < 2:
        raise ValueError(f'Expected block_size > 1, got {block_size}.')

    if error_sim_size is not None and not is_integer(block_size):
        raise TypeError(
            f'Expected int for error_sim_size, got {type(error_sim_size)}.',
        )

    if error_sim_size is not None and error_sim_size < block_size:
        raise ValueError(
            f'Expected error_sim_size >= block_size, got {error_sim_size}.',
        )

    qsearch = QSearchSynthesisPass(
        success_threshold=synthesis_epsilon,
        instantiate_options=get_instantiate_options(optimization_level),
    )

    leap = LEAPSynthesisPass(
        success_threshold=synthesis_epsilon,
        min_prefix_size=9,
        instantiate_options=get_instantiate_options(optimization_level),
    )

    if error_sim_size is not None:
        post_pam_seq: BasePass = PAMVerificationSequence(error_sim_size)
    else:
        post_pam_seq = NOOPPass()

    return Workflow(
        IfThenElsePass(
            NotPredicate(WidthPredicate(2)),
            [
                LogPass('Caching permutation-aware synthesis results.'),
                ExtractModelConnectivityPass(),
                QuickPartitioner(block_size),
                ForEachBlockPass(
                    IfThenElsePass(
                        WidthPredicate(4),
                        IfThenElsePass(
                            WidthPredicate(2),
                            NOOPPass(), 
                            EmbedAllPermutationsPass(
                                inner_synthesis=qsearch,
                                input_perm=True,
                                output_perm=False,
                                vary_topology=False,
                            ),
                        ),
                        IfThenElsePass(
                            WidthPredicate(2),
                            NOOPPass(), 
                            EmbedAllPermutationsPass(
                                inner_synthesis=leap,
                                input_perm=True,
                                output_perm=False,
                                vary_topology=False,
                            ),
                        ),
                    ),
                ),
                LogPass('Preoptimizing with permutation-aware mapping.'),
                PAMRoutingPass(),
                post_pam_seq,
                UnfoldPass(),
                RestoreModelConnectivityPass(),

                LogPass('Recaching permutation-aware synthesis results.'),
                SubtopologySelectionPass(block_size),
                QuickPartitioner(block_size),
                ForEachBlockPass(
                    IfThenElsePass(
                        WidthPredicate(4),
                        IfThenElsePass(
                            WidthPredicate(2),
                            NOOPPass(), 
                            EmbedAllPermutationsPass(
                                inner_synthesis=qsearch,
                                input_perm=True,
                                output_perm=False,
                                vary_topology=False,
                            ),
                        ),
                        IfThenElsePass(
                            WidthPredicate(2),
                            NOOPPass(), 
                            EmbedAllPermutationsPass(
                                inner_synthesis=leap,
                                input_perm=True,
                                output_perm=False,
                                vary_topology=False,
                            ),
                        ),
                    ),
                ),
                LogPass('Performing permutation-aware mapping.'),
                ApplyPlacement(),
                PAMLayoutPass(num_layout_passes),
                PAMRoutingPass(0.1),
                post_pam_seq,
                ApplyPlacement(),
                UnfoldPass(),
            ],
        ),
        name='SeqPAM Mapping',
    )



def main():
    date = datetime.datetime.now().strftime("%Y%m%d")

    # Benchmark Circuits
    benchmark_circ_dir = "data/benchmark_circuits"
    benchmark_circ_locs = glob.glob(os.path.join(benchmark_circ_dir, "*.qasm"))

    # Save Benchmark Results
    csv_save_name = f"{date}_pams_2^0.csv"
    csv_save_dir = "data/csvs/pams"

    # Save Circuits?
    circ_save_dir = "data/pams/2^0"

    # Build PAMS workflow
    # opt_level: 1=2^0, 2=2^1, 3=2^2, 4=2^3
    pam_workflow = build_seqpam_mapping_optimization_workflow(
        optimization_level=1, error_sim_size=3
    )

    data = []
    for circ_loc in sorted(benchmark_circ_locs):
        circ_name = circ_loc.split("/")[-1].split(".")[0]
        print("\n" + circ_name, end="\n\n")
        circ = Circuit.from_file(circ_loc)

        model = build_all_to_all_model(circ.num_qudits, circ.gate_set)
        stime = time.time()
        with Compiler() as compiler:
            pam_result, pass_data = compiler.compile(
                circ,
                [SetModelPass(model), pam_workflow, UnfoldPass()],
                request_data=True,
            )
        ttime = time.time() - stime

        if circ_save_dir:
            pam_result.save(os.path.join(circ_save_dir, circ_name + ".qasm"))

        run_data = {
            "circuit_name": circ_name,
            "org_gate_count": count_large_gates(circ),
            "res_gate_count": count_large_gates(pam_result),
            "time": ttime,
            "error": pass_data.error,
        }
        data.append(run_data)

        df = pd.DataFrame(data)
        df.to_csv(os.path.join(csv_save_dir, csv_save_name))


if __name__ == "__main__":
    main()
