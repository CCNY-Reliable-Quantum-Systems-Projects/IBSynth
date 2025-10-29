import os
import glob
import time
import pandas as pd

from bqskit.ir import Circuit
from bqskit.compiler import Compiler
from bqskit.passes import QuickPartitioner, QSearchSynthesisPass, ForEachBlockPass

from IBSynth.utils.benchmarking import count_large_gates








if __name__ == "__main__":
    circuit_dir = "data/benchmark_circuits"
    circuit_locs = glob.glob(os.path.join(circuit_dir, "*.qasm"))

    csv_save_loc = "data/csvs/qsearch/1E-5.csv"

    allowed_error = 1E-5

    data = []

    for circuit_loc in circuit_locs:
        circuit_name = circuit_loc.split("/")[-1].split(".")[0]
        circuit = Circuit.from_file(circuit_loc)
        stime = time.time()
        with Compiler() as compiler:
            parted_circuit = compiler.compile(circuit, [QuickPartitioner()])
            synth_circuit = compiler.compile(parted_circuit, [ForEachBlockPass(QSearchSynthesisPass(), replace_filter="less-than-multi")])
        ttime = time.time() - stime

        block_idxs = []
        block_diffs = []
        org_counts = []
        synth_counts = []
        errors = []
        for i, (org_block, syn_block) in enumerate(zip(parted_circuit, synth_circuit)):
            block_idxs.append(i)

            org_count = count_large_gates(org_block)
            syn_count = count_large_gates(syn_block)

            block_diffs.append(org_count - syn_count)
            synth_counts.append(syn_count)
            org_counts.append(org_count)

            errors.append(org_block.get_unitary().get_distance_from(syn_block.get_unitary()))

        sorted_tuple = sorted(zip(block_diffs, synth_counts, org_counts, errors, block_idxs), key=lambda x: x[0], reverse=True)

        cumm_error = 0.0
        total_count = 0
        for block_diff, synth_count, org_count, error, sorted_block_idxs in sorted_tuple:
            
            possible_error = cumm_error + error

            if possible_error > allowed_error:
                total_count += org_count
            else:
                total_count += synth_count
                cumm_error = possible_error

        round = {
            "circuit": circuit_name,
            "org_count": count_large_gates(circuit),
            "final_count": total_count,
            "final_error": cumm_error,
            "total_time": ttime
        }
        data.append(round)

        df = pd.DataFrame(data)
        df.to_csv(csv_save_loc)

        print(f"Circuit {circuit_name} with {total_count} cnots and {cumm_error} in {ttime} seconds")
                                              
