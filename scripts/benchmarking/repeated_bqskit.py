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
    for x in range(3):
        csv_save_loc = f"data/csvs/qsearch/interblock_motivation_1E-5_1E-8_run{x}.csv"

        allowed_error = 1e-5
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
                            SetRandomSeedPass(x),
                            ForEachBlockPass(
                                QSearchSynthesisPass(success_threshold=1e-8),
                                replace_filter="less-than-multi",
                            )
                        ],
                        request_data=True,
                    )
                
                # res_blocks = []
                # org_blocks = []
                # diffs = []
                # idxs = []
                # # Handle error overflow
                # for i, (res_block, org_block) in enumerate(zip(inter_circuit_res, parted_inter_circuit)):
                #     res_blocks.append(res_block)
                #     org_blocks.append(org_block)

                #     diffs.append(count_large_gates(org_block) - count_large_gates(res_block))

                #     idxs.append(i)
                
                # temp_circuit_res = Circuit(inter_circuit_res.num_qudits)
                # pass_error = 0.0
                # for (diff, res_block, org_block, idx) in sorted(zip(diffs, res_blocks, org_blocks, idxs), key=lambda x: x[0], reverse=True):
                #     if diff > 0:
                #         temp_round_error = pass_error + res_block.get_unitary().get_distance_from(org_block.get_unitary())

                #         if calc_error(total_error, temp_round_error) > allowed_error:
                #             temp_circuit_res.append(org_block)
                #             pass_error += org_block.get_unitary().get_distance_from(org_block.get_unitary())
                #             not_finished = False

                #         else:
                #             temp_circuit_res.append(res_block)
                #             pass_error = temp_round_error

                #     else:
                #         pass_error += org_block.get_unitary().get_distance_from(org_block.get_unitary())
                #         temp_circuit_res.append(org_block)

                # org_blocks = []
                # syn_blocks = []
                # block_idxs = []
                # block_diffs = []
                # for idx, (org_block, syn_block) in enumerate(zip(inter_circuit_res, parted_inter_circuit)):
                #     diff = count_large_gates(org_block) - count_large_gates(syn_block)
                #     org_blocks.append(org_block)
                #     syn_blocks.append(syn_block)
                #     block_idxs.append(idx)
                #     block_diffs.append(diff)
                
                # parted_inter_circuit = Circuit(parted_inter_circuit.num_qudits)
                # round_error = 0
                # stop_run = False
                # syn_idx = []
                # print(block_diffs)
                # sorted_tuple = sorted(zip(block_diffs, org_blocks, syn_blocks, block_idxs), key=lambda x: x[0], reverse=True)
                # for (diff, org_block, syn_block, block_idx) in sorted_tuple:
                #     if diff > 0:
                #         temp_round_error = round_error + org_block.get_unitary().get_distance_from(syn_block.get_unitary())
                #         temp_total_error = calc_error(total_error, temp_round_error)
                #         if temp_total_error > allowed_error:
                #             # parted_circuit.append(org_block)
                #             stop_run = True
                #         else:
                #             # parted_circuit.append(syn_block)
                #             round_error = temp_round_error
                #             syn_idx.append(block_idx)

                #     # else:
                #     #     parted_circuit.append(org_block)
                # # print(f"Syn idx {syn_idx}")
                # for i in range(len(block_idxs)):
                #     if i in syn_idx:
                #         parted_inter_circuit.append(syn_blocks[i])
                #     else:
                #         parted_inter_circuit.append(org_blocks[i])



                pass_res = count_large_gates(inter_circuit_res)

                if results[-1] - pass_res < results[0] * 0.01:
                    not_finished = False

                round_error = 0.0
                for op_res, op in zip(inter_circuit_res, parted_inter_circuit):
                    round_error += op.get_unitary().get_distance_from(op_res.get_unitary())
                print(f"Pass error: {round_error}")
                total_error = calc_error(total_error, round_error)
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
                "final count": (results[-1] if errors[-1] < allowed_error or len(errors) == 1 else results[-2]),
                "counts": results,
                "total_time": (ttimes[-1] if errors[-1] < allowed_error or len(errors) == 1 else ttimes[-2]),
                "times": ttimes,
                "total error": (errors[-1] if errors[-1] < allowed_error or len(errors) == 1 else errors[-2]),
                "errors": errors,
            }
            data.append(round_data)
            df = pd.DataFrame(data)
            df.to_csv(csv_save_loc)
