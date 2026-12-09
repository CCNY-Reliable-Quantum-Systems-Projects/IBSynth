from bqskit.ir import Circuit, Operation


def count_large_gates(circuit_like: Operation | Circuit | list[Operation]):

    if isinstance(circuit_like, Operation):
        operation = circuit_like.gate._circuit.copy()
        operation.unfold_all()
        num_large_gates = 0
        for gate in operation.gate_set:
            if gate.num_qudits == 1:
                continue
            num_large_gates += operation.count(gate)
    elif isinstance(circuit_like, Circuit):
        circuit = circuit_like.copy()
        circuit.set_params(circuit_like.params)
        circuit.unfold_all()
        num_large_gates = 0
        for gate in circuit.gate_set:
            if gate.num_qudits == 1:
                continue
            num_large_gates += circuit.count(gate)
    else:
        operations = circuit_like
        num_large_gates = 0
        for operation in operations:
            for gate in operation.gate._circuit.gate_set:
                if gate.num_qudits == 1:
                    continue
                num_large_gates += operation.gate._circuit.count(gate)

    return num_large_gates
