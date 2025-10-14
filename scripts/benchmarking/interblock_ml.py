import os
import time
import glob
import torch
import time
import datetime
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

device_name = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device_name)


def calculate_error(error1, error2):
    return 1 - ((1 - error1) * (1 - error2))


if __name__ == "__main__":
    date = datetime.datetime.now().strftime("%Y%m%d")

    bench_circ_dir = "data/benchmark_circuits/trans/benchmarks_official"

    circuit_locs = glob.glob(os.path.join(bench_circ_dir, "*.qasm"))

    # Collect data for csv
    data = []

    # Set Error threshold allowed
    allowed_error = 1e-3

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
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 128
    NUM_EPOCHS = 100
    CSV_PATH = "data/dataset_multi/data.csv"  # Path to your data CSV
    AUTOENCODER_WEIGHTS_PATH = (
        "unitary_autoencoder.pth"  # Path to your saved autoencoder
    )

    model_name = "binary_classifier1"
    scaler_loc = "binary_classifier1.joblib"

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

    classifier.load_state_dict(torch.load(model_name + ".pth", map_location=device))

    # CSV Saving
    save_csv_name = f"{date}_interblock_v2.1_ml_repeated_stopping_1perc_inclusive_targ_func_{model_name}.csv"
    save_csv_dir = "data/benchmark_circuits/"

    print(circuit_locs)
    for circuit_loc in sorted(circuit_locs):
        data_rounds = []
        for x in range(num_rounds):
            circuit = Circuit.from_file(circuit_loc)
            total_errors = []
            total_error = 0.0

            total_qsearch_time = 0.0
            total_interblock_time = 0.0
            run_results = [circuit.gate_counts[CNOTGate()]]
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
                parted_circuit, pass_data = compiler.compile(
                    out_interblock_circuit,
                    [
                        QuickPartitioner(),
                        NNForEachBlockPass(
                            IfThenElsePass(
                                WidthPredicate(3), NOOPPass(), QSearchSynthesisPass()
                            ),
                            # Model stuff
                            model=classifier,
                            autoencoder=autoencoder,
                            scaler_loc=scaler_loc,
                            # BQSkit Stuff
                            calculate_error_bound=True,
                            replace_filter="less-than-multi",
                        ),
                    ],
                    request_data=True,
                )
                qsearch_time = time.time() - stime
                total_qsearch_time += qsearch_time
                total_error = calculate_error(total_error, pass_data.error)
                run_results.append(count_large_gates(parted_circuit))

            # Keep Running while returns
            print("Circuit:", circuit_name)
            incl_func = inclusion_all

            while keep_running and pass_count < num_passes:
                with Compiler() as compiler:

                    stime = time.time()
                    print("Interblock Started")
                    (
                        out_interblock_circuit,
                        interblock_error,
                        target_points_used,
                        num_interblocks,
                    ) = interblock_ml(
                        parted_circuit=parted_circuit,
                        inclusion_function=incl_func,
                        model=classifier,
                        encoder=autoencoder,
                        scaler_loc=scaler_loc,
                        # compiler=compiler,
                        return_error=True,
                        # use_cnn_encoder=False
                        # success_threshold=1e-10
                    )
                    interblocks_counts.append(num_interblocks)
                    num_block_points.append(len(target_points_used))
                    interblock_time = time.time() - stime
                    total_interblock_time += interblock_time
                    timings.append(total_interblock_time + total_qsearch_time)

                    total_error = calculate_error(total_error, interblock_error)
                    total_errors.append(total_error)

                    # out_interblock_circuit.unfold_all()

                    pass_1_res = count_large_gates(out_interblock_circuit)
                    print("Interblock Res:", pass_1_res)
                    if run_results[-1] - pass_1_res < run_results[-1] * 0.01:  # cnots
                        keep_running = False

                    if total_error > allowed_error:
                        keep_running = False

                    run_results.append(pass_1_res)
                    pass_count += 1

                    if len(target_points_used) == 0:
                        exit

                    incl_func = make_point_inclusion(target_points_used)

                    parted_circuit = out_interblock_circuit.copy()
                    parted_circuit.set_params(out_interblock_circuit.params)

            curr_run_data = {
                "circuit_loc": circuit_loc.split(".")[0].split("/")[-1],
                "org_gate_counts": circuit.gate_counts[CNOTGate()],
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
                "org_gate_counts": circuit.gate_counts[CNOTGate()],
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
