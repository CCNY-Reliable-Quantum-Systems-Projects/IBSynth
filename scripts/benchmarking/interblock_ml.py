import os
import time
import glob
import torch
import time
import datetime
import joblib
import pandas as pd

from bqskit.ir import Circuit
from bqskit.ir.gates import CNOTGate
from bqskit.compiler import Compiler
from bqskit.passes import (
    QuickPartitioner,
    QSearchSynthesisPass,
    WidthPredicate,
    IfThenElsePass,
    NOOPPass,
    SetRandomSeedPass,
    ForEachBlockPass
)

from IBSynth.interblock.core import interblock_ml
from IBSynth.ml.NNforeach import NNForEachBlockPass
from IBSynth.utils.benchmarking import count_large_gates
from IBSynth.ml.autoencoder import UnitaryAutoencoder
from IBSynth.ml.decision import BinaryClassifier
from IBSynth.interblock.inclusion import (
    inclusion_all,
    gen_incl_point_func,
    make_point_inclusion,
)

# device_name = "cuda" if torch.cuda.is_available() else "cpu"
device_name = "cpu"
device = torch.device(device_name)


def calculate_error(error1, error2):
    return 1 - ((1 - error1) * (1 - error2))


if __name__ == "__main__":
    date = datetime.datetime.now().strftime("%Y%m%d")

    bench_circ_dir = "data/benchmark_circuits"

    circuit_locs = glob.glob(os.path.join(bench_circ_dir, "*.qasm"))

    # Collect data for csv
    data = []

    # Set Error threshold allowed
    allowed_error = 1e-5

    # ROUNDS // PASSES
    num_rounds = 1
    num_passes = 15

    # INITIALIZE MODEL

    AE_NUM_QUBITS = 3
    AE_LATENT_DIM = 32
    AE_NERF_DIM = 4
    AE_HIDDEN_DIMS = [1024, 512, 256]

    # Classifier Config
    CLASSIFIER_HIDDEN_DIMS = [256, 128, 128, 64, 64, 32, 16, 8, 4]

    # Training Config
    AUTOENCODER_WEIGHTS_PATH = (
        "models/autoencoder/unitary_autoencoder copy.pth"  # Path to your saved autoencoder
    )

    model_name = "binary_classifier1"
    scaler_loc = "models/classifier/binary_classifier1.joblib"

    # You need to know the size of the 'other_features' from get_block_fv
    # Let's assume it returns a vector of size 1
    OTHER_FEATURES_DIM = 1
    CLASSIFIER_INPUT_DIM = AE_LATENT_DIM + OTHER_FEATURES_DIM

    autoencoder = UnitaryAutoencoder(
        num_qubits=AE_NUM_QUBITS,
        latent_dim=AE_LATENT_DIM,
        nerf_dim=AE_NERF_DIM,
        hidden_dims=AE_HIDDEN_DIMS,
        dropout=0.1,
    )
    autoencoder.load_state_dict(
        torch.load(AUTOENCODER_WEIGHTS_PATH, map_location=device)
    )

    classifier = BinaryClassifier(
        input_dim=CLASSIFIER_INPUT_DIM, hidden_dims=CLASSIFIER_HIDDEN_DIMS
    ).to(device)

    classifier.load_state_dict(torch.load("models/classifier/" + model_name + ".pth", map_location=device))

    scaler = joblib.load(scaler_loc)


    bqskit_ml_workflow = [
        SetRandomSeedPass(2),
        NNForEachBlockPass(
            [
                IfThenElsePass(WidthPredicate(2), NOOPPass(), QSearchSynthesisPass(success_threshold=1E-8))
            ],
            model=classifier,
            autoencoder=autoencoder,
            scaler=scaler,
            replace_filter="less-than-multi",
        )
    ]


    # CSV Saving
    save_csv_name = f"{date}_1E-5_1E-8_{model_name}_run3.csv"
    save_csv_dir = "data/csvs/interblock_ml"

    print(circuit_locs)
    for circuit_loc in sorted(circuit_locs):
        data_rounds = []
        for x in range(num_rounds):
            circuit = Circuit.from_file(circuit_loc)
            total_errors = []
            total_error = 0.0

            total_qsearch_time = 0.0
            total_interblock_time = 0.0
            run_results = [count_large_gates(circuit)]
            # Prevent uneccesary runs
            keep_running = True
            pass_count = 0
            timings = []

            interblocks_counts = []
            num_block_points = []

            circuit_name = circuit_loc.split(".")[0].split("/")[-1]

            out_interblock_circuit = circuit.copy()

            with Compiler() as compiler:
                print("Pass", pass_count + 1)

                stime = time.time()
                print("Reg Run Started")
                out_parted_circuit = compiler.compile(out_interblock_circuit, [QuickPartitioner()])
                syn_parted_circuit, pass_data = compiler.compile(
                    out_parted_circuit,
                    workflow = bqskit_ml_workflow,
                    # [
                    #     # QuickPartitioner(),
                    #     SetRandomSeedPass(0),
                    #     NNForEachBlockPass(
                    #         [QSearchSynthesisPass(success_threshold=1E-8)],
                    #         # Model stuff
                    #         model=classifier,
                    #         autoencoder=autoencoder,
                    #         scaler=scaler,
                    #         # BQSkit Stuff
                    #         calculate_error_bound=True,
                    #         replace_filter="less-than-multi",
                    #     ),
                    # ],
                    request_data=True,
                )
                qsearch_time = time.time() - stime
                total_qsearch_time += qsearch_time


                org_blocks = []
                syn_blocks = []
                block_idxs = []
                block_diffs = []
                opt_res = 0
                for idx, (org_block, syn_block) in enumerate(zip(out_parted_circuit, syn_parted_circuit)):
                    diff = count_large_gates(org_block) - count_large_gates(syn_block)
                    opt_res += count_large_gates(syn_block)
                    org_blocks.append(org_block)
                    syn_blocks.append(syn_block)
                    block_idxs.append(idx)
                    block_diffs.append(diff)
                print(f"OPT RES: {opt_res}")
                parted_circuit = Circuit(syn_parted_circuit.num_qudits)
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
                for i, (org_block, syn_block) in enumerate(zip(out_parted_circuit, syn_parted_circuit)):
                    if i in syn_idx:
                        parted_circuit.append(syn_block)
                    else:
                        parted_circuit.append(org_block)

                total_error = calculate_error(total_error, round_error)
                run_results.append(count_large_gates(parted_circuit))
                total_errors.append(total_error)

            # Keep Running while returns
            print("Circuit:", circuit_name)
            incl_func = inclusion_all

            if total_error > allowed_error or run_results[0] - run_results[-1] < run_results[0] * 0.01 or stop_run:
                keep_running = False

            while keep_running and pass_count < num_passes:
                stime = time.time()
                print("Interblock Started")
                (
                    out_interblock_circuit,
                    interblock_error,
                    target_points_used,
                    num_interblocks,
                    dont_continue
                ) = interblock_ml(
                    parted_circuit=parted_circuit,
                    inclusion_function=incl_func,
                    # model=classifier,
                    # autoencoder=autoencoder,
                    # scaler=scaler,
                    # compiler=compiler,
                    workflow=bqskit_ml_workflow,
                    return_error=True,
                    current_error=total_error,
                    error_bound=allowed_error
                    # use_cnn_encoder=False
                    # success_threshold=1e-10
                )
                interblock_time = time.time() - stime
                interblocks_counts.append(num_interblocks)
                num_block_points.append(len(target_points_used))
                
                total_interblock_time += interblock_time
                timings.append(total_interblock_time + total_qsearch_time)

                total_error = calculate_error(total_error, interblock_error)
                total_errors.append(total_error)

                # out_interblock_circuit.unfold_all()

                pass_1_res = count_large_gates(out_interblock_circuit)
                print("Interblock Res:", pass_1_res)
                if run_results[-1] - pass_1_res < run_results[-1] * 0.01:  # cnots
                    keep_running = False

                if total_error > allowed_error or dont_continue:
                    keep_running = False

                run_results.append(pass_1_res)
                pass_count += 1

                if len(target_points_used) == 0:
                    exit

                incl_func = make_point_inclusion(target_points_used)
                # incl_func = inclusion_all

                parted_circuit = out_interblock_circuit.copy()
                parted_circuit.set_params(out_interblock_circuit.params)

            curr_run_data = {
                "circuit_loc": circuit_loc.split(".")[0].split("/")[-1],
                "org_gate_counts": count_large_gates(circuit),
                # "pass_1_results": pass_1_res,
                # "pass_2_results": pass_2_res,
                "gate_counts": run_results,
                "final_count": run_results[-1],
                "total_fullpass_time": total_qsearch_time,
                "total_interblock_time": total_interblock_time,
                "total_time": total_qsearch_time + total_interblock_time,
                "timings": timings,
                "total_errors": total_errors,
                "Final_error": total_errors[-1],
                "Interblocks_used": interblocks_counts,
                "frames_used": num_block_points,
            }
            if num_rounds > 1:
                data_rounds.append(curr_run_data)
            else:
                data.append(curr_run_data)

        if num_rounds > 1:
            curr_run_data = {
                "circuit_loc": circuit_loc.split(".")[0].split("/")[-1],
                "org_gate_counts": count_large_gates(circuit),
                "avg_res_counts": sum([x["gate_counts"][-1] for x in data_rounds])
                / num_rounds,
                "avg_time": sum([x["total_time"] for x in data_rounds]) / num_rounds,
                "avg_fullpass_time": sum(
                    [x["total_fullpass_time"] for x in data_rounds]
                )
                / num_rounds,
                "avg_interblock_time": sum(
                    [x["total_interblock_time"] for x in data_rounds]
                )
                / num_rounds,
                "avg_errors": sum([x["total_errors"][-1] for x in data_rounds])
                / num_rounds,
                "data_rounds_full_data": data_rounds,
            }
            data.append(curr_run_data)

        df = pd.DataFrame(data=data)
        df.to_csv(os.path.join(save_csv_dir, save_csv_name), index=False)
