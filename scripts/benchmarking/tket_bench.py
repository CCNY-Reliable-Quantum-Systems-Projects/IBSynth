import datetime
import glob
import os
import pandas as pd
import time

from pytket import Circuit
from pytket.qasm import circuit_from_qasm, circuit_to_qasm
from pytket.extensions.qiskit import AerBackend


if __name__ == "__main__":

    date = datetime.datetime.now().strftime("%Y%m%d")

    circuit_dir = "data/benchmark_circuits/trans/benchmarks_official"
    circuit_locs = glob.glob(os.path.join(circuit_dir, "*.qasm"))

    csv_name = f"{date}_tket_benchmarking2.csv"
    csv_dir = "data/benchmark_circuits"

    data = []

    for circuit_loc in circuit_locs:
        circuit_name = circuit_loc.split(".")[0].split("/")[-1]
        print(circuit_name)
        circuit = circuit_from_qasm(circuit_loc)
        org_count = circuit.n_2qb_gates()
        stime = time.time()

        backend = AerBackend()
        print("Start Count:", org_count)
        print("start compiling")
        circuit = backend.get_compiled_circuit(circuit, optimisation_level=3)
        opt_count = circuit.n_2qb_gates()
        print("End Count:", opt_count)

        circuit_to_qasm(circuit, f"data/benchmark_circuits/tket/{circuit_name}.qasm")

        circ_data = {
            "circ_name": circuit_name,
            "og_count": org_count,
            "opt_count": opt_count,
            "time": time.time() - stime,
        }
        data.append(circ_data)
        df = pd.DataFrame(data=data)
        df.to_csv(os.path.join(csv_dir, csv_name), index=False)
