import os
import time
import glob
import torch
import time
import datetime
import pandas as pd
import numpy as np

from bqskit.ir import Circuit, CircuitPoint
from bqskit.ir.gates import CNOTGate
from bqskit.compiler import Compiler
from bqskit.passes import (
    QuickPartitioner,
    ForEachBlockPass,
    QSearchSynthesisPass,
    WidthPredicate,
    IfThenElsePass,
    NOOPPass,
    SetRandomSeedPass
)

from IBSynth.interblock.core import interblock
from IBSynth.interblock.selectiveforeach import SelectiveForEachBlockPass
from IBSynth.utils.benchmarking import count_large_gates
from IBSynth.interblock.inclusion import (
    gen_incl_point_func,
    inclusion_function_even,
    inclusion_function_odd,
    inclusion_all,
    inclusion_none,
)

device_name = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device_name)


def calculate_error(error1, error2):
    return 1 - ((1 - error1) * (1 - error2))


if __name__ == "__main__":
    bench_circ_dir = "data/tket"

    date = datetime.datetime.now().strftime("%Y%m%d")

    # CSV Saving
    save_csv_name = f"{date}_1E-5_1E-8_tket_run0.csv"
    save_csv_dir = "data/csvs/interblock/"

    circuit_locs = glob.glob(os.path.join(bench_circ_dir, "*.qasm"))

    data = []

    allowed_error = 1e-5

    num_rounds = 1
    num_passes = 15

    print(circuit_locs)
    for circuit_loc in sorted(circuit_locs):
        data_rounds = []
        for x in range(num_rounds):


            workflow = [
                # QuickPartitioner(),
                SetRandomSeedPass(0),
                ForEachBlockPass(
                    [
                        IfThenElsePass(WidthPredicate(2), NOOPPass(), QSearchSynthesisPass(success_threshold=1E-8))
                    ],
                    # BQSkit Stuff
                    calculate_error_bound=True,
                    replace_filter="less-than-multi",
                ),
            ]


            circuit = Circuit.from_file(circuit_loc)
            total_errors = []
            total_error = 0.0

            total_qsearch_time = 0.0
            total_interblock_time = 0.0
            total_time = 0.0
            run_results = [count_large_gates(circuit)]
            # Prevent uneccesary runs
            keep_running = True
            pass_count = 0
            timings = []
            circuit_name = circuit_loc.split(".")[0].split("/")[-1]

            out_interblock_circuit = circuit.copy()
            out_interblock_circuit.set_params(circuit.params)

            num_interblocks = []
            num_frames_used = []

            with Compiler() as compiler:
                print("Pass", pass_count + 1)

                stime = time.time()
                print("Reg Run Started")
                out_parted_circuit = compiler.compile(out_interblock_circuit, [QuickPartitioner()])
                parted_circuit, pass_data = compiler.compile(
                    out_parted_circuit,
                    workflow,
                    # [
                    #     # QuickPartitioner(),
                    #     SetRandomSeedPass(x + 1),
                    #     ForEachBlockPass(
                    #         [
                    #             IfThenElsePass(WidthPredicate(2), NOOPPass(), QSearchSynthesisPass(success_threshold=1E-8))
                    #         ],
                    #         # BQSkit Stuff
                    #         calculate_error_bound=True,
                    #         replace_filter="less-than-multi",
                    #     ),
                    # ],
                    request_data=True,
                )
                qsearch_time = time.time() - stime
                total_qsearch_time += qsearch_time
                total_time += total_qsearch_time


                org_blocks = []
                syn_blocks = []
                block_idxs = []
                block_diffs = []
                for idx, (org_block, syn_block) in enumerate(zip(out_parted_circuit, parted_circuit)):
                    diff = count_large_gates(org_block) - count_large_gates(syn_block)
                    org_blocks.append(org_block)
                    syn_blocks.append(syn_block)
                    block_idxs.append(idx)
                    block_diffs.append(diff)
                
                parted_circuit = Circuit(parted_circuit.num_qudits)
                round_error = 0
                stop_run = False
                syn_idx = []
                print(block_diffs)
                sorted_tuple = sorted(zip(block_diffs, org_blocks, syn_blocks, block_idxs), key=lambda x: x[0], reverse=True)
                for (diff, org_block, syn_block, block_idx) in sorted_tuple:
                    if diff > 0:
                        temp_round_error = round_error + org_block.get_unitary().get_distance_from(syn_block.get_unitary())
                        temp_total_error = calculate_error(total_error, temp_round_error)
                        if temp_total_error > allowed_error:
                            # parted_circuit.append(org_block)
                            stop_run = True
                        else:
                            # parted_circuit.append(syn_block)
                            round_error = temp_round_error
                            syn_idx.append(block_idx)

                    # else:
                    #     parted_circuit.append(org_block)
                # print(f"Syn idx {syn_idx}")
                for i in range(len(block_idxs)):
                    if i in syn_idx:
                        parted_circuit.append(syn_blocks[i])
                    else:
                        parted_circuit.append(org_blocks[i])

                total_error = calculate_error(total_error, round_error)
                run_results.append(count_large_gates(parted_circuit))
                total_errors.append(total_error)
                

            incl_func = inclusion_all

            if total_error > allowed_error or run_results[0] - run_results[-1] < run_results[0] * 0.01:
                keep_running = False

            # Keep Running while returns
            print("Circuit:", circuit_name)
            while keep_running and pass_count < num_passes:
                # with Compiler() as compiler:

                print("Interblock Started")
                stime = time.time()
                parted_circuit, interblock_error, points_used, interblock_count, dont_continue = (
                    interblock(
                        parted_circuit=parted_circuit,
                        inclusion_function=incl_func,
                        return_error=True,
                        workflow=workflow,
                        current_error=total_error,
                        error_bound=allowed_error
                        # success_threshold=1e-10
                    )
                )
                interblock_time = time.time() - stime
                total_interblock_time += interblock_time
                total_time += interblock_time
                timings.append(interblock_time)
                num_interblocks.append(interblock_count)
                num_frames_used.append(len(points_used))

                total_error = calculate_error(total_error, interblock_error)
                total_errors.append(total_error)

                pass_1_res = count_large_gates(parted_circuit)
                print("Interblock Res:", pass_1_res)
                if run_results[-1] - pass_1_res < run_results[-1] * 0.01:  # cnots
                    # if run_results[-1] - pass_1_res < 10:
                    keep_running = False

                if total_error > allowed_error or dont_continue:
                    keep_running = False

                run_results.append(pass_1_res)
                pass_count += 1

                incl_func = gen_incl_point_func(points_used)
                # incl_func = inclusion_all

            curr_run_data = {
                "circuit_loc": circuit_loc.split(".")[0].split("/")[-1],
                "org_gate_counts": count_large_gates(circuit),
                # "pass_1_results": pass_1_res,
                # "pass_2_results": pass_2_res,
                "gate_counts": run_results,
                "final_count": run_results[-1],
                "total_fullpass_time": total_qsearch_time,
                "total_interblock_time": total_interblock_time,
                "total_time": total_time,
                "timings": timings,
                "total_errors": total_errors,
                "Final_error": total_errors[-1],
                "Interblocks_used": num_interblocks,
                "frames_used": num_frames_used,
            }
            if num_rounds > 1:
                data_rounds.append(curr_run_data)
            else:
                data.append(curr_run_data)

        if num_rounds > 1:
            curr_run_data = {
                "circuit_loc": circuit_loc.split(".")[0].split("/")[-1],
                "org_gate_counts": count_large_gates(circuit),
                "res_counts_avg": np.average([x["gate_counts"][-1] for x in data_rounds]),
                "res_counts": [x["gate_counts"][-1] for x in data_rounds],
                "gate_counts": [x["gate_counts"] for x in data_rounds],
                "time_avg": sum([x["total_time"] for x in data_rounds]) / num_rounds,
                "time": [x["total_time"] for x in data_rounds],
                "timings": [x["timings"] for x in data_rounds],
                "fullpass_time_avg": sum(
                    [x["total_fullpass_time"] for x in data_rounds]
                )
                / num_rounds,
                "interblock_time_avg": sum(
                    [x["total_interblock_time"] for x in data_rounds]
                )
                / num_rounds,
                "errors_avg": sum([x["total_errors"][-1] for x in data_rounds])
                / num_rounds,
                "errors": [x["total_errors"][-1] for x in data_rounds],
                "data_rounds_full_data": data_rounds,
            }
            data.append(curr_run_data)

        df = pd.DataFrame(data=data)
        df.to_csv(os.path.join(save_csv_dir, save_csv_name), index=False)
