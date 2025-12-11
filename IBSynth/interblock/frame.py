from typing import List
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count

from bqskit.ir import Circuit, Operation, CircuitRegion
from bqskit.ir import CircuitPoint
from bqskit.ir.gates import CNOTGate, CircuitGate

from IBSynth.utils.benchmarking import count_large_gates


def score_frame_interblock(circuit: Circuit, interblock_region: CircuitRegion):
    frame_interblock = circuit.copy()
    frame_interblock.set_params(circuit.params)
    frame_interblock.fold(interblock_region)
    total_score = 0
    for op in frame_interblock:
        if not isinstance(op.gate, CircuitGate):
            continue
        score = count_large_gates(op)
        total_score += score
    return total_score


class CircuitFrame:
    # mapping from gate in self.circuit to original block location, helps in identifying overlaps

    def __init__(
        self,
        block_points: List[CircuitPoint],
        blocks: List[Operation],
        target_point: CircuitPoint,
        interblock_size: int = 3,
    ):

        self._gate_registry: dict[CircuitPoint, CircuitPoint] = {}

        # Calculate the qubit mappings to original circuit
        self.qubit_mapping = []
        for op in blocks:
            self.qubit_mapping += op.location
        self.qubit_mapping = list(set(sorted(self.qubit_mapping)))

        self.target_point = target_point

        self.num_qudits = len(self.qubit_mapping)
        self.interblock_size = interblock_size
        self.block_points = block_points

        (
            self.circuit,
            self.block_regions,
            self.interblock_regions,
            self.interblock_scores,
        ) = self.append_blocks_and_interblock(block_points, blocks, target_point)
        # self.reduce_frame()

    def append_blocks_and_interblock(
        self,
        block_points: List[CircuitPoint],
        blocks: List[Operation],
        target_point: CircuitPoint,
    ) -> None:
        """New interblock construction methodology (reducing number of surrounds needed)"""

        circuit = Circuit(len(self.qubit_mapping))

        block_regions = {}

        surround_points = []

        # Add blocks in order
        for block, block_point in zip(blocks, block_points):
            block_loc_frame = [
                self.qubit_mapping.index(qubit) for qubit in block.location
            ]

            block_regions[block_point] = []

            block_circ = block.gate._circuit.copy()
            block_circ.set_params(block.params)

            # Append per operation to maintain appropriate regions
            for i, op in enumerate(block_circ):
                op_loc_frame = [block_loc_frame[i] for i in op.location]

                op_cycle = circuit.append_gate(op.gate, op_loc_frame, op.params)
                op_point = CircuitPoint(op_cycle, op_loc_frame[0])

                block_regions[block_point].append(op_point)
                self._gate_registry[op_point] = block_point

                if block_point == target_point:
                    if i == 0:
                        surround_points.append(op_point)
                    if i == 1:
                        surround_points.append(op_point)
                    if i == 2:
                        surround_points.append(None)
                        surround_points.append(op_point)
                    if i > 2:
                        surround_points[2] = surround_points[-1]
                        surround_points[-1] = op_point

                    # print(f"Surround Points for {target_point}: {surround_points}")

            block_regions[block_point] = circuit.get_region(block_regions[block_point])

        surround_points = list(set(surround_points))

        interblock_regions = []
        interblock_scores = []
        # if surround_points[0] == surround_points[1]:
        #     interblock_region = circuit.surround(surround_points[0], num_qudits=3)
        #     if interblock_region.num_qudits == 3 and circuit.is_valid_region(interblock_region):
        #         interblock_regions.append(interblock_region)
        #         interblock_scores.append(score_frame_interblock(circuit, interblock_region))

        # else:
        while len(surround_points) != 0:
            surround_point = surround_points.pop(0)
            if surround_point is None:
                continue
            interblock_region = circuit.surround(surround_point, 3)

            if (
                interblock_region.num_qudits == self.interblock_size
                and circuit.is_valid_region(interblock_region)
                and interblock_region not in interblock_regions
            ):
                interblock_regions.append(interblock_region)
                interblock_region_score = score_frame_interblock(
                    circuit, interblock_region
                )
                # print(f"Interblock Region found: {interblock_region_score}")
                interblock_scores.append(interblock_region_score)
            else:
                # print("I Region Skipped")
                continue

            for i, region in enumerate(interblock_regions):
                if region == interblock_region or region is None:
                    continue

                if interblock_region.overlaps(region):
                    # print("Interblocks Overlap")
                    if interblock_scores[i] > interblock_scores[-1]:
                        # print("Popped")
                        interblock_regions.pop()
                        interblock_scores.pop()
                        break
                    else:
                        # print("Noned")
                        interblock_regions[i] = None
                        interblock_scores[i] = None
            # print(f"surround point len: {len(surround_points)}")
            # print(f"Interblock scores: {interblock_scores}")
        interblock_regions = [
            interblock_region
            for interblock_region in interblock_regions
            if interblock_region is not None
        ]
        interblock_scores = [
            interblock_score
            for interblock_score in interblock_scores
            if interblock_score is not None
        ]

        # print("Overlapping in original appending")
        # print(interblock_scores)
        # for i, interblock_region in enumerate(interblock_regions):
        # for j, interblock_region1 in enumerate(interblock_regions[i:]):
        # print(interblock_region.overlaps(interblock_region1), end=" ")
        # print()
        # print(f"Final Scores for {target_point}: {interblock_scores}")
        return circuit, block_regions, interblock_regions, interblock_scores

    def reduce_frame(self):
        """
        Reduces the frame to only include blocks that overlap with the
        interblock (synthesis) region by leveraging the robust remove_points method.
        """

        points_to_remove = []

        # Identify all elementary gates (points) that belong to blocks
        # which DO NOT overlap with the interblock region.
        for block_point in self.block_points:
            # If a block's region does not overlap the interblock region,
            # mark all of its constituent gates for removal.
            block_region = self.block_regions[block_point]
            remove_block = True
            for interblock_region in self.interblock_regions:
                if interblock_region.overlaps(block_region):
                    remove_block = False

            if remove_block:
                points_to_remove += list(block_region.points)

        # Use our single, trusted remove_points method to do the actual removal
        # and metadata reconstruction. This avoids duplicating complex logic.
        self.remove_points(points_to_remove)

    def remove_points(self, remove_points: List[CircuitPoint]):
        """
        Rebuilds the frame's circuit, excluding the specified points, and
        correctly recalculates all associated metadata like regions and registries.

        ToDo: Make faster
        1. Can we purely remove the operations at those points in place? (not creating a new object?)
        2. If we must recreate a new object is there a faster way to do postprocessing?
        """
        if not remove_points:
            return

        new_circuit = Circuit(self.circuit.num_qudits)
        new_gate_registry = {}

        # Temporary storage for points belonging to each region after removal
        # The key is the original block_point, value is a list of new CircuitPoints
        temp_block_points_map = {bp: [] for bp in self.block_points}
        temp_interblocks_points = [[] for _ in self.interblock_regions]

        for point, _ in self.circuit._dag.items():
            if point in remove_points:
                continue

            original_block_point = self._gate_registry.get(point)
            if original_block_point is None:
                # This case should ideally not happen, but as a safeguard:
                continue

            op = self.circuit.get_operation(point)
            new_cycle_index = new_circuit.append(op)
            new_point = CircuitPoint(new_cycle_index, point[1])

            # Update registry and temporary point lists
            new_gate_registry[new_point] = original_block_point
            temp_block_points_map[original_block_point].append(new_point)

            if len(self.interblock_regions) > 0:
                interblock_overlaps = [
                    interblock_region.overlaps(point)
                    for interblock_region in self.interblock_regions
                ]
                if any(interblock_overlaps):
                    interblock_idx_to_keep = 0
                    best_score = 0
                    for i, interblock_region in enumerate(self.interblock_regions):
                        if interblock_overlaps[i]:
                            if self.interblock_scores[i] > best_score:
                                interblock_idx_to_keep = i
                                best_score = self.interblock_scores[i]
                    temp_interblocks_points[interblock_idx_to_keep].append(new_point)
                # for i, interblock_region in enumerate(self.interblock_regions):

                #     if interblock_region.overlaps(point):
                #         temp_interblocks_points[i].append(new_point)

        # Now, commit the new state
        self.circuit = new_circuit
        self._gate_registry = new_gate_registry

        # Rebuild block_regions and block_points from scratch
        new_block_regions = {}
        new_block_points = []
        for block_point, points_list in temp_block_points_map.items():
            if points_list:  # Only keep blocks that still have gates
                new_block_points.append(block_point)
                new_block_regions[block_point] = self.circuit.get_region(points_list)

        self.block_points = new_block_points
        self.block_regions = new_block_regions

        # Rebuild interblock_region
        if temp_interblocks_points:
            # self.interblock_region = self.circuit.get_region(temp_interblocks_points)
            self.interblock_regions = []
            self.interblock_scores = []
            for temp_interblock_points in temp_interblocks_points:
                try:
                    region = self.circuit.get_region(temp_interblock_points)
                except:
                    continue
                if region.empty:
                    continue
                score = score_frame_interblock(new_circuit, region)
                self.interblock_regions.append(region)
                self.interblock_scores.append(score)

        else:
            # If no interblock gates remain, the region becomes invalid
            self.interblock_regions = []
            self.interblock_scores = []

    # def replace_region(self, region, subcircuit, location):
    #     new_circuit = Circuit(self.circuit.num_qudits)
    #     new_gate_registry = {}

    #     # Temporary storage for points belonging to each region after removal
    #     # The key is the original block_point, value is a list of new CircuitPoints
    #     temp_block_points_map = {bp: [] for bp in self.block_points}
    #     temp_interblocks_points = [[] for _ in self.interblock_regions]

    #     subcircuit_added = False
    #     qubits_passed = {qubit: False for qubit in location}
    #     for point, _ in self.circuit._dag.items():
    #         if region.overlaps(point):
    #             qubits_passed[point[1]] = True
    #             all_qubits_passed = all([qbool for _, qbool in qubits_passed.items()])
    #             if not subcircuit_added and all_qubits_passed:
    #                 new_circuit.append_circuit(subcircuit, location)
    #                 subcircuit_added = True
    #             continue

    #         original_block_point = self._gate_registry.get(point)
    #         if original_block_point is None:
    #             # This case should ideally not happen, but as a safeguard:
    #             continue

    #         op = self.circuit.get_operation(point)
    #         new_cycle_index = new_circuit.append(op)
    #         new_point = CircuitPoint(new_cycle_index, point[1])

    #         # Update registry and temporary point lists
    #         new_gate_registry[new_point] = original_block_point
    #         if original_block_point in [val for val in temp_block_points_map.values()]:
    #             temp_block_points_map[original_block_point].append(new_point)

    #         if len(self.interblock_regions) > 0:
    #             for i, interblock_region in enumerate(self.interblock_regions):
    #                 if interblock_region.overlaps(point):
    #                     temp_interblocks_points[i].append(new_point)

    #     # Now, commit the new state
    #     self.circuit = new_circuit
    #     self._gate_registry = new_gate_registry

    #     # Rebuild block_regions and block_points from scratch
    #     new_block_regions = {}
    #     new_block_points = []
    #     for block_point, points_list in temp_block_points_map.items():
    #         if points_list:  # Only keep blocks that still have gates
    #             try:
    #                 new_block_regions[block_point] = self.circuit.get_region(points_list)
    #                 new_block_points.append(block_point)
    #             except:
    #                 continue

    #     self.block_points = new_block_points
    #     self.block_regions = new_block_regions

    #     # Rebuild interblock_region
    #     if temp_interblocks_points:
    #         # self.interblock_region = self.circuit.get_region(temp_interblocks_points)
    #         self.interblock_regions = []
    #         self.interblock_scores = []
    #         for temp_interblock_points in temp_interblocks_points:
    #             temp_region = self.circuit.get_region(temp_interblock_points)
    #             if temp_region.empty:
    #                 continue
    #             score = score_frame_interblock(new_circuit, temp_region)
    #             self.interblock_regions.append(temp_region)
    #             self.interblock_scores.append(score)

    #     else:
    #         # If no interblock gates remain, the region becomes invalid
    #         self.interblock_regions = []
    #         self.interblock_scores = []

    def replace_region(self, region: CircuitRegion, subcircuit: Circuit, location):
        region_qubits = region.location
        # max_front_cycle = region.min_cycle
        # min_end_cycle = region.max_cycle

        # for region_qubit in region_qubits:
        #     if region[region_qubit][0] > max_front_cycle:
        #         max_front_cycle = region[region_qubit][0]
        #     if region[region_qubit][1] < min_end_cycle:
        #         min_end_cycle = region[region_qubit][1]

        new_circuit = Circuit(self.circuit.num_qudits)
        subcircuit_added = False

        new_gate_registry = {}
        new_block_region_points = {block_point: [] for block_point in self.block_points}
        new_interblock_region_points = [
            [] for interblock_region in self.interblock_regions
        ]

        subcircuit_ready = [False for _ in region.location]

        for point, _ in self.circuit._dag.items():
            block_point = self._gate_registry[point]

            if region.overlaps(point):
                subcircuit_ready[list(region.location).index(point[1])] = True
                if all(subcircuit_ready) and not subcircuit_added:
                    cycle = new_circuit.append_circuit(
                        subcircuit, location, as_circuit_gate=True
                    )
                    new_gate_registry[CircuitPoint(cycle, location[0])] = block_point
                    try:
                        new_block_region_points[block_point].append(
                            CircuitPoint(cycle, location[0])
                        )
                    except:
                        # print()
                        subcircuit_added = True
                        continue
                    subcircuit_added = True
                continue

            op = self.circuit.get_operation(point)

            op_cycle = new_circuit.append(op)
            new_op_point = CircuitPoint(op_cycle, op.location[0])

            new_gate_registry[new_op_point] = block_point
            if block_point in list(new_block_region_points.keys()):
                new_block_region_points[block_point].append(new_op_point)
            # try:
            #     new_block_region_points[block_point].append(new_op_point)
            # except:
            #     print("", end="")
            if len(self.interblock_regions) > 0:
                interblock_overlaps = [
                    interblock_region.overlaps(point)
                    for interblock_region in self.interblock_regions
                ]
                if any(interblock_overlaps):
                    interblock_idx_to_keep = 0
                    best_score = 0
                    for i, interblock_region in enumerate(self.interblock_regions):
                        if interblock_overlaps[i]:
                            if self.interblock_scores[i] > best_score:
                                interblock_idx_to_keep = i
                                best_score = self.interblock_scores[i]
                    new_interblock_region_points[interblock_idx_to_keep].append(
                        new_op_point
                    )

            # for i, interblock_region in enumerate(self.interblock_regions):
            #     if interblock_region.overlaps(point):
            #         new_interblock_region_points[i].append(new_op_point)
        self.circuit = new_circuit
        self._gate_registry = new_gate_registry
        # if not subcircuit_added:
        # print("BIG PROBLEM")
        new_block_regions = {}
        new_block_points = []
        for block_point, op_points in new_block_region_points.items():
            if len(op_points) == 0:
                continue
            try:
                new_block_regions[block_point] = new_circuit.get_region(op_points)
                new_block_points.append(block_point)
            except:
                continue
        self.block_regions = new_block_regions
        self.block_points = new_block_points

        new_interblock_regions = []
        new_interblock_scores = []
        for op_points in new_interblock_region_points:
            if len(op_points) == 0:
                continue
            try:
                new_interblock_region = new_circuit.get_region(op_points)
                new_interblock_score = score_frame_interblock(
                    new_circuit, new_interblock_region
                )
            except:
                # print("Force Continued")
                continue
            new_interblock_regions.append(new_interblock_region)
            new_interblock_scores.append(new_interblock_score)
        self.interblock_regions = new_interblock_regions
        self.interblock_scores = new_interblock_scores


#########################
## CONSTRUCTING FRAMES ##
#########################
async def construct_frames_parallel(
    parted_circuit: Circuit, target_points: list[CircuitPoint]
) -> List[CircuitFrame]:

    # Create a list of arguments for each process
    # Each item is a tuple (parted_circuit, target_point)
    tasks = [(parted_circuit, tp) for tp in target_points]

    # Use a number of processes up to the number of CPU cores
    num_processes = cpu_count()

    print(f"Starting parallel processing with {num_processes} cores...")
    with Pool(processes=num_processes) as pool:
        # map() applies the function to each item in the tasks iterable
        # and returns a list of the results in order.
        results = pool.map(process_target_point, tasks)

    # Filter out the None results for points that didn't generate a frame
    interblock_frames = [frame for frame in results if frame is not None and len(frame.interblock_regions) > 0]

    return interblock_frames

def construct_frames(
    parted_circuit: Circuit, target_points: list[CircuitPoint], max_qubit = 7
) -> List[CircuitFrame]:

    tasks = [(parted_circuit, tp) for tp in target_points]
    
    results = [process_target_point(task) for task in tasks]

    interblock_frames = [frame for frame in results if frame is not None and len(frame.interblock_regions) > 0 and frame.circuit.num_qudits <= 7]

    return interblock_frames

def check_connection(
    parted_circuit: Circuit,
    start_point: CircuitPoint,
    interest_point: CircuitPoint,
    num_cycles: int = 5,
):
    try:
        parted_circuit.get_region([start_point, interest_point])
        return True
    except:
        return False


def process_target_point(args):
    """
    Worker function to find the best frame for a single target point.
    Takes a tuple of (parted_circuit, target_point) to work with Pool.map.
    """
    parted_circuit, target_point = args

    # Manage Predecessors
    prev_points = parted_circuit.prev(target_point)
    prev_points = [
        p for p in prev_points if check_connection(parted_circuit, target_point, p)
    ]

    # Manage Successors
    next_points = parted_circuit.next(target_point)
    next_points = [
        n for n in next_points if check_connection(parted_circuit, target_point, n)
    ]

    best_interblock_frame = None
    best_frame_score = 0
    target_block = parted_circuit.get_operation(target_point)

    # Handle when target point has successors and predecessors
    if len(prev_points) > 0 and len(next_points) > 0:
        points = prev_points + [target_point] + next_points
        blocks = parted_circuit.get_operations(points)
        frame = CircuitFrame(points, blocks, target_point)
        if len(frame.interblock_regions) > 0:
            best_interblock_frame = frame

    # Handle if there are either no predecessors or successors
    elif len(prev_points) > 0:  # Only predecessors
        points = prev_points + [target_point]
        blocks = parted_circuit.get_operations(points)
        frame = CircuitFrame(points, blocks, target_point)
        if len(frame.interblock_regions) > 0:
            best_interblock_frame = frame

    elif len(next_points) > 0:  # Only successors
        points = [target_point] + next_points
        blocks = parted_circuit.get_operations(points)
        frame = CircuitFrame(points, blocks, target_point)
        if len(frame.interblock_regions) > 0:
            best_interblock_frame = frame

    if best_interblock_frame:
        best_interblock_frame.reduce_frame()
        # print(
        #     # f"Best Interblock Frame Scores: {best_interblock_frame.interblock_scores}"
        # )
        return best_interblock_frame

    return None  # Return None if no frame was found


######################
## RESOLVING FRAMES ##
######################


def resolve_all_frames(frames: List[CircuitFrame], parted_circuit: Circuit):

    points_used = []
    for frame in frames:
        points_used += frame.block_points
    points_used = list(set(points_used))

    point_to_frames_map = defaultdict(list)

    for frame in frames:
        for point in frame.block_points:
            point_to_frames_map[point].append(frame)

    for point, frame_group in point_to_frames_map.items():
        # print("Resolving overlapping frames func")
        resolve_overlapping_frames(point, frame_group, parted_circuit)

    return frames


def resolve_overlapping_frames(
    overlap_point: CircuitPoint, frames: List[CircuitFrame], parted_circuit: Circuit
):
    """Resolve the overlapping gates in a block used by all frames

    Loop through all gates in block:
    1. If gate is in interblock in one frame, drop in rest of frames
    2. If gate is in multiple interblocks, keep in only best interblock, drop rest
    3. If gate is in no interblocks, keep gate in only first block
    """

    # Get the overlapping circuit
    overlap_block = parted_circuit.get_operation(overlap_point)
    overlap_subcircuit = overlap_block.gate._circuit.copy()
    overlap_subcircuit.set_params(overlap_block.params)

    cycle_searches = []
    for frame in frames:
        block_loc_frame = [frame.qubit_mapping.index(x) for x in overlap_block.location]

        frame_cycle_searches = {}
        for frame_qubit in block_loc_frame:

            if overlap_point not in frame.block_regions.keys():
                frame_cycle_searches[frame_qubit] = None
                continue

            if frame_qubit in frame.block_regions[overlap_point].location:
                frame_cycle_searches[frame_qubit] = tuple(
                    (
                        frame.block_regions[overlap_point][frame_qubit][0],
                        frame.block_regions[overlap_point][frame_qubit][-1],
                    )
                )
            else:

                frame_cycle_searches[frame_qubit] = None
        cycle_searches.append(frame_cycle_searches)
        # print("frame", frame_cycle_searches)

    gates_to_remove = [[] for _ in frames]
    for op in overlap_subcircuit:
        op_qubits = [overlap_block.location[x] for x in op.location]

        gate_not_in_frame = []
        op_points_in_frames = []
        op_in_interblock = []
        for i, frame in enumerate(frames):
            cycles = cycle_searches[i]
            op_loc_frame = [frame.qubit_mapping.index(qubit) for qubit in op_qubits]

            op_not_in_region = any(
                [True if cycles[loc] is None else False for loc in op_loc_frame]
            )

            # gate_not_in_frame.append(op_not_in_region)

            if op_not_in_region:
                # print("op_not_in_region")
                # print(frame.block_regions[overlap_point])
                # print(cycles)
                # print(op_loc_frame)

                op_points_in_frames.append(None)
                op_in_interblock.append(False)
                continue

            start_cycle = max([cycles[loc][0] for loc in op_loc_frame])
            end_cycle = min([cycles[loc][1] for loc in op_loc_frame])

            op_point_in_frame = gate_in_circuit(
                frame.circuit, op.gate, op_loc_frame, (start_cycle, end_cycle)
            )

            if op_point_in_frame is None:
                # print("op_point_in_frame is None")
                op_points_in_frames.append(None)
                op_in_interblock.append(False)
                continue

            op_points_in_frames.append(op_point_in_frame)
            # print(cycles)
            for loc in op_loc_frame:
                cycles[loc] = tuple((op_point_in_frame[0] + 1, cycles[loc][1]))

            op_in_interblock.append(
                any(
                    [
                        interblock_region.overlaps(op_point_in_frame)
                        for interblock_region in frame.interblock_regions
                    ]
                )
            )

        frames_scores = [
            frame.interblock_scores
            for frame in frames
            if len(frame.interblock_scores) != 0
        ]
        interblock_avg_scores = [
            sum(frame_scores) / len(frame_scores)
            for frame_scores in frames_scores
            if len(frame_scores) != 0
        ]

        frame_target_points = [frame.target_point for frame in frames]

        counter_op_in_interblock = Counter(op_in_interblock)

        if counter_op_in_interblock[True] > 1:
            # op_in_interblock_frame_idxs = [frames.index(frame) for i, frame in enumerate(frames) if op_in_interblock[i] is True]

            max_score_idx = interblock_avg_scores.index(max(interblock_avg_scores))

            for i, frame in enumerate(frames):
                if i == max_score_idx or op_points_in_frames[i] is None:
                    continue
                gates_to_remove[i].append(op_points_in_frames[i])

        elif counter_op_in_interblock[True] == 1:
            op_in_interblock_frame_idx = op_in_interblock.index(True)

            for i, frame in enumerate(frames):
                if i == op_in_interblock_frame_idx or op_points_in_frames[i] is None:
                    continue
                gates_to_remove[i].append(op_points_in_frames[i])

        else:
            earliest_op = None
            frame_point_order = sorted(frame_target_points, key=lambda x: x[0])
            while earliest_op is None:
                if len(frame_point_order) == 0:
                    earliest_frame_idx = None
                    break
                earliest_frame_idx = frame_target_points.index(frame_point_order[0])
                earliest_op = op_points_in_frames[earliest_frame_idx]
                frame_point_order.pop(0)
            for i, frame in enumerate(frames):
                if i == earliest_frame_idx or op_points_in_frames[i] is None:
                    continue
                gates_to_remove[i].append(op_points_in_frames[i])

    for i, frame in enumerate(frames):
        if len(gates_to_remove[i]) == 0:
            continue
        else:
            # print(len(gates_to_remove), "being removed from frame", i)
            frame.remove_points(gates_to_remove[i])


def gate_in_circuit(
    circuit: Circuit, gate, gate_location: List[int], cycles
) -> CircuitPoint | None:
    # Iterate through all operations in the circuit's dependency graph
    for point in circuit._dag.keys():
        # Skip cycles that are earlier than our starting point
        if point[0] < cycles[0] or point[0] > cycles[1]:
            continue

        # Get the full operation object at this point
        op = circuit.get_operation(point)

        # The most reliable check:
        # 1. Does the gate type match?
        # 2. Does the full location (all qubits) match?
        if gate == op.gate and gate_location == list(op.location):
            return point  # We found the exact gate we're looking for

    return None  # The gate was not found
