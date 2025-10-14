"""Where the core interblock methods exist."""

from bqskit.ir import Circuit, Operation, CircuitPoint
from bqskit.compiler import Compiler
from bqskit.ir.gates import CircuitGate
from bqskit.passes import (
    NOOPPass,
    QSearchSynthesisPass,
    IfThenElsePass,
    ForEachBlockPass,
    WidthPredicate,
)

from IBSynth.interblock.frame import resolve_all_frames, construct_frames_parallel
from IBSynth.ml.NNforeach import NNForEachBlockPass

import asyncio
import time


def interblock(
    parted_circuit: Circuit,
    inclusion_function,
    compiler=None,
    return_error=True,
    workflow=[
        ForEachBlockPass(
            IfThenElsePass(WidthPredicate(3), NOOPPass(), QSearchSynthesisPass()),
            replace_filter="less-than-multi",
        )
    ],
):
    """
    Run an interblock pass over an already partitioned bqskit Circuit, returning an optimized Circuit.
    """

    target_points = [
        point for point in parted_circuit._dag.keys() if inclusion_function(point)
    ]
    target_points = list(set(target_points))
    print("Construct frames")
    stime = time.time()
    frames = asyncio.run(construct_frames_parallel(parted_circuit, target_points))
    # frames = construct_frames(parted_circuit, target_points)
    # print("Finished constructing frames in", time.time() - stime)
    cfp_time = time.time() - stime
    stime = time.time()
    print("Resolving all frames")

    frames = resolve_all_frames(frames, parted_circuit)
    raf_time = time.time() - stime
    # ===================================================================
    # START: GATE CONSERVATION CHECK
    # ===================================================================
    # 1. Count every single elementary gate in the original circuit.
    original_total_count = sum(_count_gates_in_block(op) for op in parted_circuit)

    # 2. Identify all original blocks that are covered by the final, resolved frames.
    points_in_frames = set()
    for f in frames:
        points_in_frames.update(f.block_points)

    # 3. Count the gates ONLY in the blocks that were NOT covered by any frame.
    gates_in_uncovered_blocks = 0
    for point in parted_circuit._dag.keys():
        op = parted_circuit.get_operation(point)
        if point not in points_in_frames:
            gates_in_uncovered_blocks += _count_gates_in_block(op)

    # 4. Count all the gates that are currently inside the final, resolved frames.
    #    We use `len(f.circuit)` as it represents the total elementary gates after processing.
    total_gates_in_frames = sum(len(f.circuit) for f in frames)

    # 5. The expected total is the sum of gates from the frames and the uncovered blocks.
    #    This number SHOULD equal the original total.
    expected_final_count = total_gates_in_frames + gates_in_uncovered_blocks

    # print("\n--- GATE CONSERVATION CHECK ---")
    # print(f"Original Total Gates: {original_total_count}")
    # print(f"Expected Final Gates (Frames + Uncovered): {expected_final_count}")
    # print(f" -> Gates accounted for in all resolved frames: {total_gates_in_frames}")
    # print(f" -> Gates in original blocks not in any frame: {gates_in_uncovered_blocks}")
    print("Frame Lengths:", len(frames))
    if original_total_count != expected_final_count:
        discrepancy = original_total_count - expected_final_count
        print(
            f"\n!!! DIAGNOSIS: {discrepancy} gates were lost during frame processing.\n"
        )
    else:
        print(
            "\n>>> DIAGNOSIS: Gate count is conserved. The bug is in the final assembly loop.\n"
        )
    # ===================================================================
    # END: GATE CONSERVATION CHECK
    # ===================================================================

    print("Checking number of interblocks")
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
    print(f"Total interblock count: {total_interblock_count}")
    print(f"Interblocks average scores: {interblock_scores}")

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
        if len(frame.interblock_regions) > 1:
            print(
                f"Interblocks Overlap: {frame.interblock_regions[0].overlaps(frame.interblock_regions[1])}"
            )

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
    print("Starting synthesis")

    stime = time.time()
    if compiler is None:
        compiler = Compiler()
    temp_synth_circ = compiler.compile(temp_circ, workflow)
    compiler.close()
    num_interblocks = len([op for op in temp_synth_circ])
    print("Compiled blocks:", len([op for op in temp_synth_circ]))
    compiler_time = time.time() - stime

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
                        print(f"i: {i}, len: {len(frame.interblock_regions)}")
                        if len(frame.interblock_regions) > 1:
                            print(
                                frame.interblock_regions[0].overlaps(
                                    frame.interblock_regions[1]
                                )
                            )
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

                        # interblock_circ.replace_gate(frame.interblock_point, interblock_res.gate, interblock_og.location, interblock_res.params)
                        # interblock_circ.unfold_all()

                    final_frame_circuit = frame.circuit.copy()
                    final_frame_circuit.set_params(frame.circuit.params)
                    final_frame_circuit.unfold_all()
                    cycle = final_circuit.append_circuit(
                        final_frame_circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                    points_used.append(CircuitPoint(cycle, frame.qubit_mapping[0]))

    construction_time = time.time() - stime

    print(f"Time to Construct Interblocks: {cfp_time}")
    print(f"Time to resolve overlappings: {raf_time}")
    print(f"Time to construct presynth circ: {construct_frame_circuit_time}")
    print(f"Time to Compile frames: {compiler_time}")
    print(f"Time to construct circuit: {construction_time}")
    if return_error:
        return final_circuit, sum(errors), points_used, num_interblocks
    else:
        return final_circuit, points_used, num_interblocks


def interblock_ml(
    parted_circuit: Circuit,
    inclusion_function,
    model,
    autoencoder,
    scaler_loc,
    compiler=None,
    return_error=True,
    workflow=[
        ForEachBlockPass(
            IfThenElsePass(WidthPredicate(3), NOOPPass(), QSearchSynthesisPass()),
            replace_filter="less-than-multi",
        )
    ],
) -> Circuit:
    """
    Run an interblock pass over an already partitioned bqskit Circuit, returning an optimized Circuit.
    """

    target_points = [
        point for point in parted_circuit._dag.keys() if inclusion_function(point)
    ]
    target_points = list(set(target_points))
    print("Construct frames")
    stime = time.time()
    frames = asyncio.run(construct_frames_parallel(parted_circuit, target_points))
    # frames = construct_frames(parted_circuit, target_points)
    # print("Finished constructing frames in", time.time() - stime)
    cfp_time = time.time() - stime
    stime = time.time()
    print("Resolving all frames")

    frames = resolve_all_frames(frames, parted_circuit)
    raf_time = time.time() - stime
    # ===================================================================
    # START: GATE CONSERVATION CHECK
    # ===================================================================
    # 1. Count every single elementary gate in the original circuit.
    original_total_count = sum(_count_gates_in_block(op) for op in parted_circuit)

    # 2. Identify all original blocks that are covered by the final, resolved frames.
    points_in_frames = set()
    for f in frames:
        points_in_frames.update(f.block_points)

    # 3. Count the gates ONLY in the blocks that were NOT covered by any frame.
    gates_in_uncovered_blocks = 0
    for point in parted_circuit._dag.keys():
        op = parted_circuit.get_operation(point)
        if point not in points_in_frames:
            gates_in_uncovered_blocks += _count_gates_in_block(op)

    # 4. Count all the gates that are currently inside the final, resolved frames.
    #    We use `len(f.circuit)` as it represents the total elementary gates after processing.
    total_gates_in_frames = sum(len(f.circuit) for f in frames)

    # 5. The expected total is the sum of gates from the frames and the uncovered blocks.
    #    This number SHOULD equal the original total.
    expected_final_count = total_gates_in_frames + gates_in_uncovered_blocks

    # print("\n--- GATE CONSERVATION CHECK ---")
    # print(f"Original Total Gates: {original_total_count}")
    # print(f"Expected Final Gates (Frames + Uncovered): {expected_final_count}")
    # print(f" -> Gates accounted for in all resolved frames: {total_gates_in_frames}")
    # print(f" -> Gates in original blocks not in any frame: {gates_in_uncovered_blocks}")
    print("Frame Lengths:", len(frames))
    if original_total_count != expected_final_count:
        discrepancy = original_total_count - expected_final_count
        print(
            f"\n!!! DIAGNOSIS: {discrepancy} gates were lost during frame processing.\n"
        )
    else:
        print(
            "\n>>> DIAGNOSIS: Gate count is conserved. The bug is in the final assembly loop.\n"
        )
    # ===================================================================
    # END: GATE CONSERVATION CHECK
    # ===================================================================

    print("Checking number of interblocks")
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
    print(f"Total interblock count: {total_interblock_count}")
    print(f"Interblocks average scores: {interblock_scores}")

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
        if len(frame.interblock_regions) > 1:
            print(
                f"Interblocks Overlap: {frame.interblock_regions[0].overlaps(frame.interblock_regions[1])}"
            )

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
    print("Starting synthesis")

    stime = time.time()
    if compiler is None:
        compiler = Compiler()
    temp_synth_circ = compiler.compile(
        temp_circ,
        [
            NNForEachBlockPass(
                IfThenElsePass(WidthPredicate(3), NOOPPass(), QSearchSynthesisPass()),
                model=model,
                autoencoder=autoencoder,
                scaler_loc=scaler_loc,
                replace_filter="less-than-multi",
            )
        ],
    )
    compiler.close()
    num_interblocks = len([op for op in temp_synth_circ])
    print("Compiled blocks:", len([op for op in temp_synth_circ]))
    compiler_time = time.time() - stime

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
                        print(f"i: {i}, len: {len(frame.interblock_regions)}")
                        if len(frame.interblock_regions) > 1:
                            print(
                                frame.interblock_regions[0].overlaps(
                                    frame.interblock_regions[1]
                                )
                            )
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

                        # interblock_circ.replace_gate(frame.interblock_point, interblock_res.gate, interblock_og.location, interblock_res.params)
                        # interblock_circ.unfold_all()

                    final_frame_circuit = frame.circuit.copy()
                    final_frame_circuit.set_params(frame.circuit.params)
                    final_frame_circuit.unfold_all()
                    cycle = final_circuit.append_circuit(
                        final_frame_circuit, frame.qubit_mapping, as_circuit_gate=True
                    )
                    points_used.append(CircuitPoint(cycle, frame.qubit_mapping[0]))

    construction_time = time.time() - stime

    print(f"Time to Construct Interblocks: {cfp_time}")
    print(f"Time to resolve overlappings: {raf_time}")
    print(f"Time to construct presynth circ: {construct_frame_circuit_time}")
    print(f"Time to Compile frames: {compiler_time}")
    print(f"Time to construct circuit: {construction_time}")
    if return_error:
        return final_circuit, sum(errors), points_used, num_interblocks
    else:
        return final_circuit, points_used, num_interblocks


def _count_gates_in_block(block_op: Operation) -> int:
    """Counts the elementary gates inside a single partitioned block (CircuitGate)."""
    if not isinstance(block_op.gate, CircuitGate):
        return 1
    sub_circuit = block_op.gate._circuit.copy()
    sub_circuit.set_params(block_op.params)
    return len(sub_circuit)
