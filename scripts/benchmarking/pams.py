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


def main():
    date = datetime.datetime.now().strftime("%Y%m%d")

    # Benchmark Circuits
    benchmark_circ_dir = "data/benchmark_circuits/trans/benchmarks_official"
    benchmark_circ_locs = glob.glob(os.path.join(benchmark_circ_dir, "*.qasm"))

    # Save Benchmark Results
    csv_save_name = f"{date}_2_pams_2^0.csv"
    csv_save_dir = "data/benchmark_circuits/pams"

    # Save Circuits?
    circ_save_dir = "data/benchmark_circuits/pams/2^0"

    # Build PAMS workflow
    # opt_level: 1=2^0, 2=2^1, 3=2^2, 4=2^3
    pam_workflow = build_seqpam_mapping_optimization_workflow(
        optimization_level=1, error_sim_size=3
    )

    data = []
    for circ_loc in benchmark_circ_locs:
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
