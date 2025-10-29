import time
import datetime
import glob
import os
import pandas as pd
from qiskit_ibm_runtime import QiskitRuntimeService

from qiskit import transpile, QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.transpiler.passes import RemoveBarriers
from qiskit.qasm2 import dump
from qiskit.qasm3 import load
from qiskit_ibm_runtime.fake_provider import FakeBrisbane


if __name__ == "__main__":
    circuit_locs = glob.glob("data/benchmark_circuits/*.qasm")
    circuit_names = [loc.split("/")[-1] for loc in circuit_locs]
    circuits = []

    date = datetime.datetime.now().strftime("%Y%m%d")

    # backend = FakeBrisbane()

    save_csv_dir = "data/csvs/qiskit"
    save_csv_name = f"{date}_qiskit_opt3.csv"

    data = []

    for i, circuit_loc in enumerate(circuit_locs):
        print(circuit_loc)
        circ = QuantumCircuit.from_qasm_file(circuit_loc)
        # if circ.num_qubits > backend.num_qubits:
        #     continue
        circ.remove_final_measurements()
        circ = RemoveBarriers()(circ)

        org_cnot_count = circ.count_ops()['cx']

        stime = time.time()
        trans_circ = transpile(
            circ, basis_gates=['cx', 'sx', 'x', 'rz'], optimization_level=3
        )
        ttime = time.time() - stime

        res_cnot_count = trans_circ.count_ops()['cx']

        dump(
            trans_circ, os.path.join("data/qiskit_opt3/", circuit_names[i])
        )

        run_data = {
            "circuit": circuit_names[i],
            "org_count": org_cnot_count,
            "res_count": res_cnot_count,
            "time": ttime
        }

        data.append(run_data)
        df = pd.DataFrame(data=data)
        df.to_csv(os.path.join(save_csv_dir, save_csv_name))
