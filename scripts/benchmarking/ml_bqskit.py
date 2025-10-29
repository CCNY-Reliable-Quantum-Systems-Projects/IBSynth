# Imports
import pandas as pd
import os
import glob
import time
import torch
import datetime
import statistics
import numpy as np
import joblib

from bqskit.ir import Circuit
from bqskit.compiler import Compiler
from bqskit.passes import (
    QuickPartitioner,
    QSearchSynthesisPass,
    # ForEachBlockPass,
    SetRandomSeedPass,
)

from IBSynth.interblock.newforeach import NewForEachBlockPass
from IBSynth.ml.autoencoder import UnitaryAutoencoder
from IBSynth.ml.decision import BinaryClassifier
from IBSynth.ml.NNforeach import NNForEachBlockPass
from IBSynth.utils.benchmarking import count_large_gates

# device_name = "cuda" if torch.cuda.is_available() else "cpu"
device_name = "cpu"
device = torch.device(device_name)


def run_Qsearch(parted_circuit, random_seed=0):
    stime = time.time()
    with Compiler() as compiler:
        res_parted_circuit, pass_data = compiler.compile(
            parted_circuit,
            [SetRandomSeedPass(random_seed), NewForEachBlockPass(QSearchSynthesisPass())],
            request_data=True,
        )
    ttime = time.time() - stime

    synth_time = pass_data["ForEachBlockPass_data"][-1]

    original_counts = []
    res_counts = []
    for org_part, res_part in zip(parted_circuit, res_parted_circuit):
        original_counts.append(count_large_gates(org_part))
        res_counts.append(count_large_gates(res_part))

    return res_parted_circuit, (original_counts, res_counts), ttime, synth_time


if __name__ == "__main__":

    num_runs = 1

    date = datetime.datetime.now().strftime("%Y%m%d")

    # Newest Model and Autoencoder

    # Autoencoder Config (must match the saved model)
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
        "models/autoencoder/unitary_autoencoder copy.pth"  # Path to your saved autoencoder
    )

    model_name = "binary_classifier1"
    scaler_loc = "models/classifier/binary_classifier1.joblib"
    scaler = joblib.load(scaler_loc)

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

    benchmark_data = []

    # Saving CSV
    save_csv_name = f"{date}_{model_name}_regml_tket.csv"
    save_csv_dir = "data/csvs/ml"

    # Benchmark Circuit locs
    circuit_dir = "data/tket"

    # Gather qsearch results from benchmark runs
    circuit_true_actions = {}
    circuit_variance = {}

    circuit_locs = glob.glob(os.path.join(circuit_dir, "*.qasm"))

    # Run benchmark for each circuit
    for circuit_loc in sorted(circuit_locs):
        # Run each circuit n times
        circuit_name = circuit_loc.split(".")[0].split("/")[-1]
        print(circuit_name)

        avg_data_list = []
        run_results = []
        for i in range(0, num_runs, 1):
            # if circuit_name not in circuit_true_actions.keys():
            #     continue

            circuit = Circuit.from_file(circuit_loc)

            # JUST QSEARCH

            pstime = time.time()
            with Compiler() as compiler:
                parted_circuit = compiler.compile(circuit, [QuickPartitioner()])
            partition_time = pstime - time.time()

            qsearch_res_circ, (org_lgcs, qsearch_res_lgcs), qsearch_time, reg_synth_time = run_Qsearch(
                parted_circuit, i
            )

            perf_qsearch_res_lgcs = [
                qsearch_res if qsearch_res < org_res else org_res
                for qsearch_res, org_res in zip(qsearch_res_lgcs, org_lgcs)
            ]

            true_actions = [
                1 if qsearch_res < org_res else 0
                for qsearch_res, org_res in zip(qsearch_res_lgcs, org_lgcs)
            ]
            print("Run number", i)
            print("Qsearch")
            print("time:", qsearch_time)
            print("Perfect Results:", sum(perf_qsearch_res_lgcs))
            print("Imperfect Results:", sum(qsearch_res_lgcs))

            avg_partition_lgcs = sum(org_lgcs) / len(org_lgcs)

            qsearch_error = 0.0

            for org_block, opt_block in zip(parted_circuit, qsearch_res_circ):
                qsearch_error += float(
                    org_block.get_unitary().get_distance_from(opt_block.get_unitary())
                )

            partition_depths = [op.gate._circuit.depth for op in parted_circuit]
            partition_depths_avg = sum(partition_depths) / len(partition_depths)

            print("ML")
            stime = time.time()
            scompilertime = time.time()
            with Compiler() as compiler:
                tcompilertime = time.time() - scompilertime
                ml_opt_circuit, pass_data = compiler.compile(
                    parted_circuit,
                    [
                        SetRandomSeedPass(i),
                        NNForEachBlockPass(
                            [QSearchSynthesisPass()],
                            model=classifier,
                            autoencoder=autoencoder,
                            scaler=scaler,
                            calculate_error_bound=True,
                        ),
                    ],
                    request_data=True,
                )
                ecompilertime = time.time()
            ecompilertime = time.time() - ecompilertime
            ml_time = time.time() - stime
            print("time:", ml_time)
 
            pred_classes = pass_data["ForEachBlockPass_data"][-1]
            split_timing = pass_data["ForEachBlockPass_data"][-2]


            true_positive = 0  # Model = 1, and correct
            false_positive = 0  # Model = 1, and false
            true_negative = 0  # Model = 0, and correct
            false_negative = 0  # Model = 0, and false

            true_positive_partitions = []
            false_positive_partitions = []
            true_negative_partitions = []
            false_negative_partitions = []

            correctness = []
            org_counts = []
            opt_counts = []
            perf_opt_counts = []
            missclassified_org_counts = []
            for j, (opt_op, org_op) in enumerate(zip(ml_opt_circuit, parted_circuit)):
                org_count = count_large_gates(org_op)
                opt_count = count_large_gates(opt_op)

                org_counts.append(org_count)
                opt_counts.append(opt_count)

                if opt_count < org_count:
                    perf_opt_counts.append(opt_count)
                else:
                    perf_opt_counts.append(org_count)

                if opt_op.num_qudits != 3:
                    continue

                # print(pred_classes[j], true_actions[j])

                if pred_classes[j] == 0:
                    if true_actions[j] == 0:
                        # print("TN")
                        true_negative += 1
                        true_negative_partitions.append(org_count)
                    else:
                        # print("FN")
                        false_negative += 1
                        false_negative_partitions.append(org_count)

                elif pred_classes[j] == 1:
                    if true_actions[j] == 1:
                        # print("TP")
                        true_positive += 1
                        true_positive_partitions.append(org_count)
                    else:
                        # print("FP")
                        false_positive += 1
                        false_positive_partitions.append(org_count)

                else:
                    print("THERE IS A PROBLEM")

                # print(true_actions[j], pred_classes[j])
                if true_actions[j] == pred_classes[j] or org_count > opt_count:
                    correctness.append(1)

                else:
                    correctness.append(0)
                    missclassified_org_counts.append(org_count)
                    # print("INCORRECT")
            print("Imperfect Results:", sum(opt_counts))
            print("Perfect Results:", sum(perf_opt_counts))
            run_results.append(perf_opt_counts)
            # Calc model accuracies
            if len(true_positive_partitions) == 0:
                TP_mean = 0
                TP_max = 0
                TP_min = 0
            else:
                TP_mean = statistics.mean(true_positive_partitions)
                TP_max = max(true_positive_partitions)
                TP_min = min(true_positive_partitions)

            if len(false_positive_partitions) == 0:
                FP_mean = 0
                FP_max = 0
                FP_min = 0
            else:
                FP_mean = statistics.mean(false_positive_partitions)
                FP_max = max(false_positive_partitions)
                FP_min = min(false_positive_partitions)

            if len(true_negative_partitions) == 0:
                TN_mean = 0
                TN_max = 0
                TN_min = 0
            else:
                TN_mean = statistics.mean(true_negative_partitions)
                TN_max = max(true_negative_partitions)
                TN_min = min(true_negative_partitions)

            if len(false_negative_partitions) == 0:
                FN_mean = 0
                FN_max = 0
                FN_min = 0
            else:
                FN_mean = statistics.mean(false_negative_partitions)
                FN_max = max(false_negative_partitions)
                FN_min = min(false_negative_partitions)

            if true_positive == 0 and false_negative == 0:
                recall = 0
            else:
                recall = true_positive / (true_positive + false_negative)

            if false_positive == 0 and true_negative == 0:
                fpr = 0
            else:
                fpr = false_positive / (false_positive + true_negative)

            if true_positive == 0 and false_positive == 0:
                precision = 0
            else:
                precision = true_positive / (true_positive + false_positive)

            if true_positive + false_negative != 0:
                sensitivity = true_positive / (true_positive + false_negative)
            else:
                sensitivity = 1
            
            if true_negative + false_positive != 0:
                specificity = true_negative / (true_negative + false_positive)
            else:
                specificity = 1

            
            if true_positive + false_positive != 0:
                ppv = true_positive / (true_positive + false_positive)
            else:
                ppv = 1

            if true_negative + false_negative != 0:
                npv = true_negative / (true_negative + false_negative)
            else:
                npv = 1

            # Current run data
            run_data = {
                "Circuit Name": circuit_name,
                "run_number": i,
                "qsearch_res": sum(qsearch_res_lgcs),
                "qsearch_perf_res": sum(perf_qsearch_res_lgcs),
                "qsearch_time": qsearch_time,
                "qsearch_synth_time": reg_synth_time,
                "ml_time": ml_time,
                "ml_synth_time": split_timing[2],
                "ml_inference_time": split_timing[1],
                "imperf_large_gate_count": sum(opt_counts),
                "perf_large_gate_counts": sum(perf_opt_counts),
                "accuracy": sum(correctness) / len(correctness),
                "sensitivity": sensitivity,
                "specificity": specificity,
                "ppv": ppv,
                "npv": npv,
                "Compiler Time": tcompilertime,
                "End Compiler Time": ecompilertime
            }
            avg_data_list.append(run_data)

        # Average over multiple runs (actually saved)
        avg_data = {
            # General
            "Circuit Name": circuit_name,
            "run_number": i,
            "starting_large_gate_count": sum(org_counts),
            # Qsearch
            "avg_qsearch_res": sum([data["qsearch_res"] for data in avg_data_list])
            / num_runs,
            "avg_qsearch_perf_res": sum(
                [data["qsearch_perf_res"] for data in avg_data_list]
            )
            / num_runs,
            "max_qsearch": max([data["qsearch_perf_res"] for data in avg_data_list]),
            "min_qsearch": min([data["qsearch_perf_res"] for data in avg_data_list]),
            "avg_qsearch_time": sum([data["qsearch_time"] for data in avg_data_list])
            / num_runs,
            "max_qsearch_time": max([data["qsearch_time"] for data in avg_data_list]),
            "min_qsearch_time": min([data["qsearch_time"] for data in avg_data_list]),
            "qsearch_synth_time_avg": np.average([data["qsearch_synth_time"] for data in avg_data_list]),
            "qsearch_synth_time": [data["qsearch_synth_time"] for data in avg_data_list],
            "qsearch_variance": np.sqrt(
                np.var([data["qsearch_perf_res"] for data in avg_data_list])
            ),
            "qsearch_error": qsearch_error,
            # ML
            "imperf_ml_lgc_avg": sum(
                [data["imperf_large_gate_count"] for data in avg_data_list]
            )
            / num_runs,
            "perf_large_gate_counts_avg": sum(
                [data["perf_large_gate_counts"] for data in avg_data_list]
            )
            / num_runs,
            "perf_large_gate_counts_min": min(
                [data["perf_large_gate_counts"] for data in avg_data_list]
            ),
            "perf_large_gate_counts_max": max(
                [data["perf_large_gate_counts"] for data in avg_data_list]
            ),
            "perf_large_gate_counts_std": np.sqrt(
                np.var([data["perf_large_gate_counts"] for data in avg_data_list])
            ),
            "ml_inference_time": [data["ml_inference_time"] for data in avg_data_list],
            "ml_inference_time_avg": np.average([data["ml_inference_time"] for data in avg_data_list]),
            "ml_synth_time": [data["ml_synth_time"] for data in avg_data_list],
            "ml_synth_time_avg": np.average([data["ml_synth_time"] for data in avg_data_list]),
            "ML_time": [data["ml_time"] for data in avg_data_list],
            "ML_time_avg": np.average([data["ml_time"] for data in avg_data_list]),
            "InferenceTime/bqskitTime": split_timing,
            "accuracy": [data["accuracy"] for data in avg_data_list],
            "num_1_choices": sum(pred_classes),
            "num_partitions": len(pred_classes),
            "true_positives": true_positive,
            "TP max": TP_max,
            "TP min": TP_min,
            "TP mean": TP_mean,
            "false_positives": false_positive,
            "FP max": FP_max,
            "FP min": FP_min,
            "FP mean": FP_mean,
            "true_negatives": true_negative,
            "TN max": TN_max,
            "TN min": TN_min,
            "TN mean": TN_mean,
            "false_negatives": false_negative,
            "FN max": FN_max,
            "FN min": FN_min,
            "FN mean": FN_mean,
            "recall": recall,
            "fpr": fpr,
            "precision": precision,
            "partitions_lgcs_avg": avg_partition_lgcs,
            "partitions_depth_avg": partition_depths_avg,
            "partitions_depth_max": max(partition_depths),
            "sensitivity": [data["sensitivity"] for data in avg_data_list],
            "sensitivity_avg": np.average([data["sensitivity"] for data in avg_data_list]),
            "specificity": [data["specificity"] for data in avg_data_list],
            "specificity_avg": np.average([data["specificity"] for data in avg_data_list]),
            "ppv": [data["ppv"] for data in avg_data_list],
            "ppv_avg": np.average([data["ppv"] for data in avg_data_list]),
            "npv": [data["npv"] for data in avg_data_list],
            "npv_avg": np.average([data["npv"] for data in avg_data_list]),
            "Compiler Time": [data["Compiler Time"] for data in avg_data_list],
            "End Compiler Time": [data["End Compiler Time"] for data in avg_data_list]
        }
        benchmark_data.append(avg_data)
        data_df = pd.DataFrame(data=benchmark_data)
        data_df.to_csv(
            os.path.join(save_csv_dir, save_csv_name),
            index=False,
        )



        # differences = sum(1 for a, b in zip(run_results[0], run_results[1]) if a != b)
        # print(f"There are {differences} differences!!!")

    
