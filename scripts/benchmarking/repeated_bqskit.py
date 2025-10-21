import glob
import os
import time
import pandas as pd

from bqskit.ir import Circuit
from bqskit.compiler import Compiler
from bqskit.passes import (
    QSearchSynthesisPass,
    QuickPartitioner,
    UnfoldPass,
    ForEachBlockPass,
    SetRandomSeedPass,
)

from IBSynth.utils.benchmarking import count_large_gates


def only_one_point(points_allowed):
    def incl_func(circpoint):
        if circpoint in points_allowed:
            return True
        else:
            return False

    return incl_func


def calc_error(error1, error2):
    return 1 - ((1 - error1) * (1 - error2))


if __name__ == "__main__":
    circuit_dir = "data/benchmark_circuits"
    circuit_locs = glob.glob(os.path.join(circuit_dir, "*.qasm"))

    csv_save_loc = "data/csvs/qsearch/interblock_motivation_1E-3.csv"

    allowed_error = 1e-3
    allowed_num_passes = 15
    data = []

    for circuit_loc in sorted(circuit_locs):
        circuit_name = circuit_loc.split(".")[0].split("/")[-1]
        print(circuit_name)
        circuit = Circuit.from_file(circuit_loc)

        stime = time.time()

        ttimes = []
        results = [count_large_gates(circuit)]
        errors = []

        total_error = 0
        not_finished = True
        inter_circuit = circuit.copy()
        inter_circuit.set_params(circuit.params)

        with Compiler() as compiler:
            parted_inter_circuit = compiler.compile(inter_circuit, [QuickPartitioner()])

        num_passes = 0
        while total_error < allowed_error and not_finished:
            print(num_passes)
            with Compiler() as compiler:
                inter_circuit_res, pass_data = compiler.compile(
                    parted_inter_circuit,
                    [
                        ForEachBlockPass(
                            QSearchSynthesisPass(success_threshold=1e-10),
                            replace_filter="less-than-multi",
                        )
                    ],
                    request_data=True,
                )
            
            res_blocks = []
            org_blocks = []
            diffs = []
            idxs = []
            # Handle error overflow
            for i, (res_block, org_block) in enumerate(zip(inter_circuit_res, parted_inter_circuit)):
                res_blocks.append(res_block)
                org_blocks.append(org_block)

                diffs.append(count_large_gates(org_block) - count_large_gates(res_block))

                idxs.append(i)
            
            temp_circuit_res = Circuit(inter_circuit_res.num_qudits)
            pass_error = 0.0
            for (diff, res_block, org_block, idx) in sorted(zip(diffs, res_blocks, org_blocks, idxs), reverse=True):
                if diff > 0:
                    temp_round_error = pass_error + res_block.get_unitary().get_distance_from(org_block.get_unitary())

                    if calc_error(total_error, temp_round_error) > allowed_error:
                        temp_circuit_res.append(org_block)
                        not_finished = False

                    else:
                        temp_circuit_res.append(res_block)
                        pass_error = temp_round_error

                else:
                    temp_circuit_res.append(org_block)

            inter_circuit_res = temp_circuit_res


            pass_res = count_large_gates(inter_circuit_res)

            if results[-1] - pass_res < results[0] * 0.01:
                not_finished = False

            # pass_error = 0.0
            # for op_res, op in zip(inter_circuit_res, parted_inter_circuit):
            #     pass_error += op.get_unitary().get_distance_from(op_res.get_unitary())
            print(f"Pass error: {pass_error}")
            total_error = calc_error(total_error, pass_error)
            errors.append(total_error)
            results.append(pass_res)
            
            ptime = time.time() - stime

            inter_circuit_res.unfold_all()
            with Compiler() as compiler:
                parted_inter_circuit = compiler.compile(
                    inter_circuit_res, [QuickPartitioner()]
                )

            
            ttimes.append(ptime)
            num_passes += 1
            if num_passes == allowed_num_passes:
                not_finished = False

        round_data = {
            "circuit name": circuit_name,
            "org count": count_large_gates(circuit),
            "final count": results[-1],
            "counts": results,
            "total_time": ttimes[-1],
            "times": ttimes,
            "total error": errors[-1],
            "errors": errors,
        }
        data.append(round_data)
        df = pd.DataFrame(data)
        df.to_csv(csv_save_loc)
