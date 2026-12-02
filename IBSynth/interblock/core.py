"""Where the core interblock methods exist."""

from bqskit.ir import Circuit, Operation, CircuitPoint, CircuitIterator
from bqskit.compiler import Compiler
from bqskit.ir.gates import CircuitGate
from bqskit.passes import (
    NOOPPass,
    QSearchSynthesisPass,
    IfThenElsePass,
    ForEachBlockPass,
    WidthPredicate,
    SetRandomSeedPass
)

from IBSynth.interblock.frame import resolve_all_frames, construct_frames_parallel
from IBSynth.ml.NNforeach import NNForEachBlockPass
from IBSynth.utils.benchmarking import count_large_gates
import asyncio
import time

from copy import deepcopy, copy

def calculate_error(error1, error2):
    return 1 - ((1 - error1) * (1 - error2))

def interblock(
    parted_circuit: Circuit,
    inclusion_function,
    compiler: Compiler | None = None,
    return_error=True,
    workflow=[
        SetRandomSeedPass(0),
        ForEachBlockPass(
            [
                IfThenElsePass(WidthPredicate(2), NOOPPass(), QSearchSynthesisPass(success_threshold=1E-8))
            ],
            replace_filter="less-than-multi",
        )
    ],
    current_error: float = 0.0,
    error_bound: float = 1E-3
):
    """
    Run an interblock pass over an already partitioned bqskit Circuit, returning an optimized Circuit.
    """

    target_points = [
        point for point in parted_circuit._dag.keys() if inclusion_function(point)
    ]
    target_points = list(set(target_points))
    stime = time.time()
    frames = asyncio.run(construct_frames_parallel(parted_circuit, target_points))
    cfp_time = time.time() - stime
    stime = time.time()

    frames = resolve_all_frames(frames, parted_circuit)
    raf_time = time.time() - stime

    frame_counts = [count_large_gates(frame.circuit) for frame in frames]
    interblock_counts = [
        len([region for region in frame.interblock_regions if region is not None])
        for frame in frames
    ]
    total_interblock_count = sum(interblock_counts)

    interblock_scores = [
        sum(frame.interblock_scores) / len(frame.interblock_scores)
        for frame in frames
        if len(frame.interblock_scores) != 0
    ]

    stime = time.time()
    target_points = [frame.target_point for frame in frames]

    all_frame_locations = []
    for frame in frames:
        all_frame_locations += frame.block_points

    ids = []
    temp_circ = Circuit(parted_circuit.num_qudits)
    interblocks_points = []
    original_interblocks = []
    for i, target_point in enumerate(target_points):
        frame = frames[i]
        if len(frame.interblock_regions) == 0:
            interblocks_points.append(None)
            original_interblocks.append(None)
            continue

        frame_circuit = frame.circuit.copy()
        frame_circuit.set_params(frame.circuit.params)

        interblock_points = []
        interblocks = []
        for interblock_region in frame.interblock_regions:
            if interblock_region is None or interblock_region.empty:
                interblock_points.append(None)
                interblocks.append(None)
                continue
            interblock_point = frame_circuit.fold(interblock_region)

            frame_interblock_op = frame_circuit.get_operation(interblock_point)
            interblock_mapping = [
                frame.qubit_mapping[i] for i in frame_interblock_op.location
            ]

            frame_interblock_circ = frame_interblock_op.gate._circuit.copy()
            frame_interblock_circ.set_params(frame_interblock_op.params)
            frame_interblock_circ.unfold_all()
            cycle = temp_circ.append_circuit(
                frame_interblock_circ, interblock_mapping, as_circuit_gate=True
            )

            interblocks.append(frame_interblock_circ)
            interblock_points.append(CircuitPoint(cycle, interblock_mapping[0]))

            frame_circuit.unfold_all()

        interblocks_points.append(interblock_points)
        original_interblocks.append(interblocks)

    construct_frame_circuit_time = time.time() - stime

    stime = time.time()
    if compiler is None:
        compiler = Compiler(ip='localhost')
    temp_synth_circ = compiler.compile(temp_circ, workflow)
    num_interblocks = len([op for op in temp_synth_circ])
    compiler_time = time.time() - stime

    # Analyze error
    interblock_errors = []
    optimizaiton_res = []
    locations_in_lists = []
    for i in range(len(interblocks_points)):
        interblock_points = interblocks_points[i]
        if interblock_points is None:
            continue
        for j in range(len(interblock_points)):
            interblock_point = interblock_points[j]
            if interblock_point is None:
                continue
            org_interblock = original_interblocks[i][j]
            synth_interblock = temp_synth_circ.get_operation(interblock_point)
            interblock_errors.append(org_interblock.get_unitary().get_distance_from(synth_interblock.get_unitary()))

            optimizaiton_res.append(count_large_gates(org_interblock) - count_large_gates(synth_interblock))

            locations_in_lists.append((i, j))
    
    curr_round_error = 0.0
    dont_continue = False
    for i, (diff, error, location_in_lists) in enumerate(sorted(zip(optimizaiton_res, interblock_errors, locations_in_lists), key=lambda x: x[0], reverse=True)):
        curr_round_error += error
        theoretical_error = calculate_error(current_error, curr_round_error)
        if theoretical_error > error_bound:
            interblocks_points[location_in_lists[0]][location_in_lists[1]] = None
            original_interblocks[location_in_lists[0]][location_in_lists[1]] = None
            dont_continue = True



    stime = time.time()
    points_used = []
    errors = []
    final_circuit = Circuit(parted_circuit.num_qudits)
    for point in parted_circuit._dag.keys():
        if point not in all_frame_locations:
            final_circuit.append(parted_circuit.get_operation(point))
        else:
            if point in target_points:
                target_point_idx = target_points.index(point)

                frame = frames[target_point_idx]
                if len(frame.interblock_regions) == 0:
                    final_circuit.append_circuit(
                        frame.circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                else:
                    interblock_points = interblocks_points[target_point_idx]
                    org_frame_interblocks = original_interblocks[target_point_idx]

                    for i, interblock_point in enumerate(interblock_points):
                        if (
                            interblock_point is None
                            or len(frame.interblock_regions) == 0
                        ):
                            continue
                        interblock_res = temp_synth_circ.get_operation(interblock_point)
                        interblock_res_circ = interblock_res.gate._circuit.copy()
                        interblock_res_circ.set_params(interblock_res.params)
                        interblock_og = org_frame_interblocks[i]
                        if interblock_res.dim == interblock_og.dim:
                            errors.append(
                                interblock_res.get_unitary().get_distance_from(
                                    interblock_og.get_unitary()
                                )
                            )
                        interblock_frame_loc = [
                            frame.qubit_mapping.index(qubit)
                            for qubit in interblock_res.location
                        ]
                        frame.replace_region(
                            frame.interblock_regions[0],
                            interblock_res_circ,
                            interblock_frame_loc,
                        )


                    final_frame_circuit = frame.circuit.copy()
                    final_frame_circuit.set_params(frame.circuit.params)
                    final_frame_circuit.unfold_all()
                    cycle = final_circuit.append_circuit(
                        final_frame_circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                    points_used.append(CircuitPoint(cycle, frame.qubit_mapping[0]))

    construction_time = time.time() - stime

    if return_error:
        return final_circuit, sum(errors), points_used, num_interblocks, dont_continue
    else:
        return final_circuit, points_used, num_interblocks, dont_continue

from IBSynth.interblock.frame import CircuitFrame, check_connection

def push_gates(frames: list[CircuitFrame], circuit: Circuit):

    new_frames = []
    new_circuit = circuit.copy()
    new_circuit.set_params(circuit.params)

    block_points = set()

    for frame in frames:
        block_points.update(frame.block_points)

    for frame in frames:
        circ_cpy = circuit.copy()
        circ_cpy.set_params(circuit.params)

        folded_point = circ_cpy.fold(frame.block_points)

        preds = circ_cpy.prev(folded_point)
        for pred in preds:
            
            if not check_connection(circ_cpy, folded_point, pred):
                continue
            
            interblock_region_locs = [region.location for region in frame.interblock_regions if region.min_cycle == 0]
            interblock_region_idxs = [frame.interblock_regions.index(region) for region in frame.interblock_regions if region.min_cycle == 0]

            if len(interblock_region_locs) == 0:
                continue
            interblock_region_locs_global = [[frame.qubit_mapping[q] for q in loc] for loc in interblock_region_locs]

            succ_op = circ_cpy.get_operation(pred)
            succ_circ = Circuit.from_operation(succ_op)
            succ_circ.unfold_all()

            shared_qubitses = [set(succ_op.location) & set(loc) for loc in interblock_region_locs_global]
            idx_shared_qubits_succs = [[succ_op.location.index(q) for q in shared_qubits] for shared_qubits in shared_qubitses]

            
            interblock_additions_gates = []
            interblock_additions_locs = []
            interblock_additions_params = []
            for idx_shared_qubits_succ in idx_shared_qubits_succs:

                good_qubits = set(deepcopy(idx_shared_qubits_succ))
                gates_to_add = []
                locs_to_add = []
                params_to_add = []

                final_subcirc = succ_circ.copy()
                moved_gate_points = []

                for op, cycle in CircuitIterator(succ_circ, reverse=True):
                    num_shared_qubits = len(list(set(op.location) & good_qubits))
                    if num_shared_qubits == 0:
                        continue
                    
                    if num_shared_qubits == 1 and len(op.location) == 2:
                        good_qubits.difference_update(set(op.location))
                    
                    op_location_global = [succ_op.location[q] for q in op.location]

                    gates_to_add.append(op.gate)
                    locs_to_add.append(op_location_global)
                    params_to_add.append(op.params)

                    moved_gate_points.append(op.location[0], cycle)

                final_subcirc.batch_pop(moved_gate_points)

                interblock_additions_gates.append(reversed(gates_to_add))
                interblock_additions_locs.append(reversed(locs_to_add))
                interblock_additions_params.append(reversed(params_to_add))

            final_subcirc.replace_with_circuit(pred, final_subcirc, as_circuit_gate=True)



        preds = circ_cpy.prev(folded_point)
        for pred in preds:
            if not check_connection(circuit, folded_point, pred) or pred in block_points:
                continue

        


def interblock_new(
    parted_circuit: Circuit,
    inclusion_function,
    compiler: Compiler | None = None,
    return_error=True,
    workflow=[
        SetRandomSeedPass(0),
        ForEachBlockPass(
            [
                IfThenElsePass(WidthPredicate(2), NOOPPass(), QSearchSynthesisPass(success_threshold=1E-8))
            ],
            replace_filter="less-than-multi",
        )
    ],
    current_error: float = 0.0,
    error_bound: float = 1E-3
):
    """
    Run an interblock pass over an already partitioned bqskit Circuit, returning an optimized Circuit.
    """

    target_points = [
        point for point in parted_circuit._dag.keys() if inclusion_function(point)
    ]
    target_points = list(set(target_points))
    stime = time.time()
    frames = asyncio.run(construct_frames_parallel(parted_circuit, target_points))
    cfp_time = time.time() - stime
    stime = time.time()

    frames = resolve_all_frames(frames, parted_circuit)
    raf_time = time.time() - stime

    frame_counts = [count_large_gates(frame.circuit) for frame in frames]
    interblock_counts = [
        len([region for region in frame.interblock_regions if region is not None])
        for frame in frames
    ]
    total_interblock_count = sum(interblock_counts)

    interblock_scores = [
        sum(frame.interblock_scores) / len(frame.interblock_scores)
        for frame in frames
        if len(frame.interblock_scores) != 0
    ]

    stime = time.time()
    target_points = [frame.target_point for frame in frames]

    all_frame_locations = []
    for frame in frames:
        all_frame_locations += frame.block_points

    temp_circ = Circuit(parted_circuit.num_qudits)
    interblocks_points = []
    original_interblocks = []
    for i, target_point in enumerate(target_points):
        frame = frames[i]
        if len(frame.interblock_regions) == 0:
            interblocks_points.append(None)
            original_interblocks.append(None)
            continue

        frame_circuit = frame.circuit.copy()
        frame_circuit.set_params(frame.circuit.params)

        interblock_points = []
        interblocks = []
        for interblock_region in frame.interblock_regions:
            if interblock_region is None or interblock_region.empty:
                interblock_points.append(None)
                interblocks.append(None)
                continue
            interblock_point = frame_circuit.fold(interblock_region)

            frame_interblock_op = frame_circuit.get_operation(interblock_point)
            interblock_mapping = [
                frame.qubit_mapping[i] for i in frame_interblock_op.location
            ]

            frame_interblock_circ = frame_interblock_op.gate._circuit.copy()
            frame_interblock_circ.set_params(frame_interblock_op.params)
            frame_interblock_circ.unfold_all()
            cycle = temp_circ.append_circuit(
                frame_interblock_circ, interblock_mapping, as_circuit_gate=True
            )

            interblocks.append(frame_interblock_circ)
            interblock_points.append(CircuitPoint(cycle, interblock_mapping[0]))

            frame_circuit.unfold_all()

        interblocks_points.append(interblock_points)
        original_interblocks.append(interblocks)

    construct_frame_circuit_time = time.time() - stime

    stime = time.time()
    if compiler is None:
        compiler = Compiler(ip='localhost')
    temp_synth_circ = compiler.compile(temp_circ, workflow)
    num_interblocks = len([op for op in temp_synth_circ])
    compiler_time = time.time() - stime

    # Analyze error
    interblock_errors = []
    optimizaiton_res = []
    locations_in_lists = []
    for i in range(len(interblocks_points)):
        interblock_points = interblocks_points[i]
        if interblock_points is None:
            continue
        for j in range(len(interblock_points)):
            interblock_point = interblock_points[j]
            if interblock_point is None:
                continue
            org_interblock = original_interblocks[i][j]
            synth_interblock = temp_synth_circ.get_operation(interblock_point)
            interblock_errors.append(org_interblock.get_unitary().get_distance_from(synth_interblock.get_unitary()))

            optimizaiton_res.append(count_large_gates(org_interblock) - count_large_gates(synth_interblock))

            locations_in_lists.append((i, j))
    
    curr_round_error = 0.0
    dont_continue = False
    for i, (diff, error, location_in_lists) in enumerate(sorted(zip(optimizaiton_res, interblock_errors, locations_in_lists), key=lambda x: x[0], reverse=True)):
        curr_round_error += error
        theoretical_error = calculate_error(current_error, curr_round_error)
        if theoretical_error > error_bound:
            interblocks_points[location_in_lists[0]][location_in_lists[1]] = None
            original_interblocks[location_in_lists[0]][location_in_lists[1]] = None
            dont_continue = True



    stime = time.time()
    points_used = []
    errors = []
    final_circuit = Circuit(parted_circuit.num_qudits)
    for point in parted_circuit._dag.keys():
        if point not in all_frame_locations:
            final_circuit.append(parted_circuit.get_operation(point))
        else:
            if point in target_points:
                target_point_idx = target_points.index(point)

                frame = frames[target_point_idx]
                if len(frame.interblock_regions) == 0:
                    final_circuit.append_circuit(
                        frame.circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                else:
                    interblock_points = interblocks_points[target_point_idx]
                    org_frame_interblocks = original_interblocks[target_point_idx]

                    for i, interblock_point in enumerate(interblock_points):
                        if (
                            interblock_point is None
                            or len(frame.interblock_regions) == 0
                        ):
                            continue
                        interblock_res = temp_synth_circ.get_operation(interblock_point)
                        interblock_res_circ = interblock_res.gate._circuit.copy()
                        interblock_res_circ.set_params(interblock_res.params)
                        interblock_og = org_frame_interblocks[i]
                        if interblock_res.dim == interblock_og.dim:
                            errors.append(
                                interblock_res.get_unitary().get_distance_from(
                                    interblock_og.get_unitary()
                                )
                            )
                        interblock_frame_loc = [
                            frame.qubit_mapping.index(qubit)
                            for qubit in interblock_res.location
                        ]
                        frame.replace_region(
                            frame.interblock_regions[0],
                            interblock_res_circ,
                            interblock_frame_loc,
                        )


                    final_frame_circuit = frame.circuit.copy()
                    final_frame_circuit.set_params(frame.circuit.params)
                    final_frame_circuit.unfold_all()
                    cycle = final_circuit.append_circuit(
                        final_frame_circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                    points_used.append(CircuitPoint(cycle, frame.qubit_mapping[0]))

    construction_time = time.time() - stime

    if return_error:
        return final_circuit, sum(errors), points_used, num_interblocks, dont_continue
    else:
        return final_circuit, points_used, num_interblocks, dont_continue
    

from IBSynth.interblock.frame import CircuitFrame

    

        






        

    
        
        
        
            


    




def interblock_precon(
    parted_circuit: Circuit,
    frames,
    target_points,
    compiler: Compiler | None = None,
    return_error=True,
    workflow=[
        SetRandomSeedPass(0),
        ForEachBlockPass(
            [
                IfThenElsePass(WidthPredicate(2), NOOPPass(), QSearchSynthesisPass(success_threshold=1E-8))
            ],
            replace_filter="less-than-multi",
        )
    ],
    current_error: float = 0.0,
    error_bound: float = 1E-3
):
    """
    Run an interblock pass over an already partitioned bqskit Circuit, returning an optimized Circuit.
    """
    target_points = list(set(target_points))
    
    stime = time.time()
    target_points = [frame.target_point for frame in frames]

    all_frame_locations = []
    for frame in frames:
        all_frame_locations += frame.block_points

    temp_circ = Circuit(parted_circuit.num_qudits)
    interblocks_points = []
    original_interblocks = []
    for i, target_point in enumerate(target_points):
        frame = frames[i]
        if len(frame.interblock_regions) == 0:
            interblocks_points.append(None)
            original_interblocks.append(None)
            continue

        frame_circuit = frame.circuit.copy()
        frame_circuit.set_params(frame.circuit.params)

        interblock_points = []
        interblocks = []
        for interblock_region in frame.interblock_regions:
            if interblock_region is None or interblock_region.empty:
                interblock_points.append(None)
                interblocks.append(None)
                continue
            interblock_point = frame_circuit.fold(interblock_region)

            frame_interblock_op = frame_circuit.get_operation(interblock_point)
            interblock_mapping = [
                frame.qubit_mapping[i] for i in frame_interblock_op.location
            ]

            frame_interblock_circ = frame_interblock_op.gate._circuit.copy()
            frame_interblock_circ.set_params(frame_interblock_op.params)
            frame_interblock_circ.unfold_all()
            cycle = temp_circ.append_circuit(
                frame_interblock_circ, interblock_mapping, as_circuit_gate=True
            )

            interblocks.append(frame_interblock_circ)
            interblock_points.append(CircuitPoint(cycle, interblock_mapping[0]))

            frame_circuit.unfold_all()

        interblocks_points.append(interblock_points)
        original_interblocks.append(interblocks)

    construct_frame_circuit_time = time.time() - stime

    stime = time.time()
    temp_synth_circ = compiler.compile(temp_circ, workflow)
    num_interblocks = len([op for op in temp_synth_circ])
    compiler_time = time.time() - stime

    # Analyze error
    interblock_errors = []
    optimizaiton_res = []
    locations_in_lists = []
    for i in range(len(interblocks_points)):
        interblock_points = interblocks_points[i]
        if interblock_points is None:
            continue
        for j in range(len(interblock_points)):
            interblock_point = interblock_points[j]
            if interblock_point is None:
                continue
            org_interblock = original_interblocks[i][j]
            synth_interblock = temp_synth_circ.get_operation(interblock_point)
            interblock_errors.append(org_interblock.get_unitary().get_distance_from(synth_interblock.get_unitary()))

            optimizaiton_res.append(count_large_gates(org_interblock) - count_large_gates(synth_interblock))

            locations_in_lists.append((i, j))
    
    curr_round_error = 0.0
    dont_continue = False
    for i, (diff, error, location_in_lists) in enumerate(sorted(zip(optimizaiton_res, interblock_errors, locations_in_lists), key=lambda x: x[0], reverse=True)):
        curr_round_error += error
        theoretical_error = calculate_error(current_error, curr_round_error)
        if theoretical_error > error_bound:
            interblocks_points[location_in_lists[0]][location_in_lists[1]] = None
            original_interblocks[location_in_lists[0]][location_in_lists[1]] = None
            dont_continue = True



    stime = time.time()
    points_used = []
    errors = []
    final_circuit = Circuit(parted_circuit.num_qudits)
    for point in parted_circuit._dag.keys():
        if point not in all_frame_locations:
            final_circuit.append(parted_circuit.get_operation(point))
        else:
            if point in target_points:
                target_point_idx = target_points.index(point)

                frame = frames[target_point_idx]
                if len(frame.interblock_regions) == 0:
                    final_circuit.append_circuit(
                        frame.circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                else:
                    interblock_points = interblocks_points[target_point_idx]
                    org_frame_interblocks = original_interblocks[target_point_idx]

                    for i, interblock_point in enumerate(interblock_points):
                        if (
                            interblock_point is None
                            or len(frame.interblock_regions) == 0
                        ):
                            continue
                        interblock_res = temp_synth_circ.get_operation(interblock_point)
                        interblock_res_circ = interblock_res.gate._circuit.copy()
                        interblock_res_circ.set_params(interblock_res.params)
                        interblock_og = org_frame_interblocks[i]
                        if interblock_res.dim == interblock_og.dim:
                            errors.append(
                                interblock_res.get_unitary().get_distance_from(
                                    interblock_og.get_unitary()
                                )
                            )
                        interblock_frame_loc = [
                            frame.qubit_mapping.index(qubit)
                            for qubit in interblock_res.location
                        ]
                        frame.replace_region(
                            frame.interblock_regions[0],
                            interblock_res_circ,
                            interblock_frame_loc,
                        )


                    final_frame_circuit = frame.circuit.copy()
                    final_frame_circuit.set_params(frame.circuit.params)
                    final_frame_circuit.unfold_all()
                    cycle = final_circuit.append_circuit(
                        final_frame_circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                    points_used.append(CircuitPoint(cycle, frame.qubit_mapping[0]))

    construction_time = time.time() - stime

    if return_error:
        return final_circuit, sum(errors), points_used, num_interblocks, dont_continue
    else:
        return final_circuit, points_used, num_interblocks, dont_continue





from IBSynth.ml.NNforeach import inference
def interblock_ml(
    parted_circuit: Circuit,
    inclusion_function,
    # model,
    # autoencoder,
    # scaler,
    compiler=None,
    return_error=True,
    workflow = None,
    current_error: float = 0.0,
    error_bound: float = 1E-3
) -> Circuit:
    """
    Run an interblock pass over an already partitioned bqskit Circuit, returning an optimized Circuit.
    """

    target_points = [
        point for point in parted_circuit._dag.keys() if inclusion_function(point)
    ]
    target_points = list(set(target_points))
    stime = time.time()
    frames = asyncio.run(construct_frames_parallel(parted_circuit, target_points))

    

        
    
    cfp_time = time.time() - stime
    stime = time.time()

    frames = resolve_all_frames(frames, parted_circuit)
    raf_time = time.time() - stime

    interblock_counts = [
        len([region for region in frame.interblock_regions if region is not None])
        for frame in frames
    ]
    total_interblock_count = sum(interblock_counts)

    interblock_scores = [
        sum(frame.interblock_scores) / len(frame.interblock_scores)
        for frame in frames
        if len(frame.interblock_scores) != 0
    ]

    stime = time.time()
    target_points = [frame.target_point for frame in frames]

    all_frame_locations = []
    for frame in frames:
        all_frame_locations += frame.block_points

    ids = []
    temp_circ = Circuit(parted_circuit.num_qudits)
    interblocks_points = []
    original_interblocks = []
    for i, target_point in enumerate(target_points):
        frame = frames[i]
        if len(frame.interblock_regions) == 0:
            interblocks_points.append(None)
            original_interblocks.append(None)
            continue

        frame_circuit = frame.circuit.copy()
        frame_circuit.set_params(frame.circuit.params)

        interblock_points = []
        interblocks = []
        for interblock_region in frame.interblock_regions:
            if interblock_region is None or interblock_region.empty:
                interblock_points.append(None)
                interblocks.append(None)
                continue
            interblock_point = frame_circuit.fold(interblock_region)

            frame_interblock_op = frame_circuit.get_operation(interblock_point)
            interblock_mapping = [
                frame.qubit_mapping[i] for i in frame_interblock_op.location
            ]

            frame_interblock_circ = frame_interblock_op.gate._circuit.copy()
            frame_interblock_circ.set_params(frame_interblock_op.params)
            frame_interblock_circ.unfold_all()
            cycle = temp_circ.append_circuit(
                frame_interblock_circ, interblock_mapping, as_circuit_gate=True
            )

            interblocks.append(frame_interblock_circ)
            interblock_points.append(CircuitPoint(cycle, interblock_mapping[0]))

            frame_circuit.unfold_all()

        interblocks_points.append(interblock_points)
        original_interblocks.append(interblocks)

    construct_frame_circuit_time = time.time() - stime

    stime = time.time()
    if compiler is None:
        compiler = Compiler()
    temp_synth_circ = compiler.compile(
        temp_circ,
        workflow=workflow
    )
    compiler.close()
    num_interblocks = len([op for op in temp_synth_circ])
    compiler_time = time.time() - stime


    # Analyze error
    interblock_errors = []
    optimizaiton_res = []
    locations_in_lists = []
    for i in range(len(interblocks_points)):
        interblock_points = interblocks_points[i]
        if interblock_points is None:
            continue

        for j in range(len(interblock_points)):
            interblock_point = interblock_points[j]
            if interblock_point is None:
                continue
            org_interblock = original_interblocks[i][j]
            synth_interblock = temp_synth_circ.get_operation(interblock_point)
            interblock_errors.append(org_interblock.get_unitary().get_distance_from(synth_interblock.get_unitary()))

            optimizaiton_res.append(count_large_gates(org_interblock) - count_large_gates(synth_interblock))

            locations_in_lists.append((i, j))
    
    curr_round_error = 0.0
    dont_continue = False
    for i, (diff, error, location_in_lists) in enumerate(sorted(zip(optimizaiton_res, interblock_errors, locations_in_lists), key=lambda x: x[0], reverse=True)):
        curr_round_error += error
        theoretical_error = calculate_error(current_error, curr_round_error)
        if theoretical_error > error_bound:
            interblocks_points[location_in_lists[0]][location_in_lists[1]] = None
            original_interblocks[location_in_lists[0]][location_in_lists[1]] = None
            dont_continue = True


    stime = time.time()
    points_used = []
    errors = []
    final_circuit = Circuit(parted_circuit.num_qudits)
    for point in parted_circuit._dag.keys():
        if point not in all_frame_locations:
            final_circuit.append(parted_circuit.get_operation(point))
        else:
            if point in target_points:
                target_point_idx = target_points.index(point)

                frame = frames[target_point_idx]
                if len(frame.interblock_regions) == 0:
                    final_circuit.append_circuit(
                        frame.circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                else:
                    interblock_points = interblocks_points[target_point_idx]
                    org_frame_interblocks = original_interblocks[target_point_idx]

                    for i, interblock_point in enumerate(interblock_points):
                        if (
                            interblock_point is None
                            or len(frame.interblock_regions) == 0
                        ):
                            continue
                        interblock_res = temp_synth_circ.get_operation(interblock_point)
                        interblock_res_circ = interblock_res.gate._circuit.copy()
                        interblock_res_circ.set_params(interblock_res.params)
                        interblock_og = org_frame_interblocks[i]
                        if interblock_res.dim == interblock_og.dim:
                            errors.append(
                                interblock_res.get_unitary().get_distance_from(
                                    interblock_og.get_unitary()
                                )
                            )
                        interblock_frame_loc = [
                            frame.qubit_mapping.index(qubit)
                            for qubit in interblock_res.location
                        ]
                        frame.replace_region(
                            frame.interblock_regions[0],
                            interblock_res_circ,
                            interblock_frame_loc,
                        )


                    final_frame_circuit = frame.circuit.copy()
                    final_frame_circuit.set_params(frame.circuit.params)
                    final_frame_circuit.unfold_all()
                    cycle = final_circuit.append_circuit(
                        final_frame_circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                    points_used.append(CircuitPoint(cycle, frame.qubit_mapping[0]))

    construction_time = time.time() - stime

    if return_error:
        return final_circuit, sum(errors), points_used, num_interblocks, dont_continue
    else:
        return final_circuit, points_used, num_interblocks, dont_continue
