import glob
import time
import pandas
from qiskit_ibm_transpiler.transpiler_service import TranspilerService
from qiskit.qasm2 import dump
from qiskit.circuit import QuantumCircuit

if __name__ == "__main__":
    circuit_locs = glob.glob("data/benchmark_circuits/trans/*.qasm")
    data = []
    for circuit_loc in circuit_locs:
        print(circuit_loc.split("/")[-1].split(".")[0])
        stime = time.time()
        circ = QuantumCircuit.from_qasm_file(circuit_loc)
        org_ops = circ.count_ops()
        cloud_transpiler_service = TranspilerService(
            ai="true",
            optimization_level=3,
        )

        transpiled_circuit = cloud_transpiler_service.run(circ)
        trans_ops = transpiled_circuit.count_ops()
        total_time = time.time() - stime
        data_curr = {
            "circ_name": circuit_loc.split("/")[-1].split(".")[0],
            "org_ops": org_ops,
            "trans_ops": trans_ops,
            "time": total_time,
        }
        data.append(data_curr)

        df = pandas.DataFrame(data=data)
        df.to_csv("data/benchmark_circuits/qiskit_ai_0804.csv", index=False)
