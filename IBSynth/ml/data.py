from typing import List

import csv
import os
import torch
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm
from einops import rearrange

from bqskit.ir import Circuit
from bqskit.ir.gates import XGate
from bqskit.utils.math import canonical_unitary

from IBSynth.ml.perturbations import generate_unitary_perturbation
from IBSynth.utils.benchmarking import count_large_gates

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


# --- Helper Functions (keep these as they are from your original script) ---
def get_data_from_csv(csv_file_path: str) -> tuple[List[str], List[int]]:
    """
    Reads circuit file paths and determines the best action from a CSV file.
    """
    locs = []
    actions = []
    bests = {}

    base_dataset_dir = csv_file_path.split("/")
    base_dataset_dir.pop()
    base_dataset_dir = "/".join(base_dataset_dir)

    with open(csv_file_path, mode="r", newline="", encoding="utf-8") as file:
        csv_reader = csv.reader(file)
        next(csv_reader)

        temp_data = []
        circuit_to_idx_map = {}

        for i, row in enumerate(csv_reader):
            full_path = os.path.join(base_dataset_dir, row[0])

            if full_path not in circuit_to_idx_map:
                circuit_to_idx_map[full_path] = len(temp_data)
                temp_data.append(
                    {"path": full_path, "best_reward": -float("inf"), "action": 0, "qubits": [-1, -1, -1]}
                )

            idx = circuit_to_idx_map[full_path]
            current_reward = float(row[8])
            # Datasets without the q0/q1/q2 location columns keep the
            # [-1, -1, -1] placeholder; those features are unused by the
            # 32 + 5 + 1 feature set.
            if len(row) > 12:
                temp_data[idx]['qubits'] = [int(row[10]), int(row[11]), int(row[12])]
            if current_reward > temp_data[idx]["best_reward"]:
                if row[1].strip() in ["LEAP", "Qsearch"] and current_reward > 0:
                    temp_data[idx]["action"] = 1
                    temp_data[idx]["best_reward"] = current_reward
                else:
                    temp_data[idx]["action"] = 0
                    temp_data[idx]["best_reward"] = 0.0
            

    blocks = []
    block_qubits = []
    for item in tqdm(temp_data):
        path = item["path"]
        if os.path.exists(path):
            subcirc = Circuit.from_file(path)
            if subcirc.num_qudits == 3:
                locs.append(path)
                blocks.append(subcirc)
                actions.append(item["action"])
                block_qubits.append(item["qubits"])

    return blocks, locs, actions, block_qubits



def get_block_fv(block: Circuit):


    return torch.tensor([count_large_gates(block)], dtype=torch.float32, device=device)





class UnitaryDataset3Qubit(Dataset):
    def __init__(self, csv_location, num_perturbations=0, use_canonical=True):
        self.blocks, self.block_paths, self.block_labels, _ = get_data_from_csv(
            csv_location
        )
        self.unitaries = [
            (
                canonical_unitary(block.get_unitary().numpy)
                if use_canonical
                else block.get_unitary()
            )
            for block in self.blocks
        ]
        self.num_perturbations = num_perturbations
        self.group_size = 1 + self.num_perturbations
        self.use_canonical = use_canonical

        self.tensors = []
        self.labels = []
        for unitary, label in zip(self.unitaries, self.block_labels):
            unitary_tensor = torch.from_numpy(unitary).to(
                dtype=torch.cfloat, device=device
            )
            final_tensor = torch.stack(
                [unitary_tensor.real, unitary_tensor.imag], dim=0
            ).float()
            self.tensors.append(final_tensor)
            self.labels.append(label)

            for i in range(num_perturbations):
                perturbation = generate_unitary_perturbation(8, 1e-3)
                perturbed_unitary = perturbation @ unitary
                if self.use_canonical:
                    perturbed_unitary = canonical_unitary(perturbed_unitary)
                unitary_tensor = torch.from_numpy(perturbed_unitary).to(
                    dtype=torch.cfloat, device=device
                )
                final_tensor = torch.stack(
                    [unitary_tensor.real, unitary_tensor.imag], dim=0
                ).float()
                self.tensors.append(final_tensor)
                self.labels.append(label)

    def __len__(self):
        # The total length is the number of original items times
        # (1 for the original + the number of perturbations)
        return len(self.tensors)

    def __getitem__(self, idx):
        return self.tensors[idx], self.labels[idx]








































class FVDataset3Qubit(Dataset):
    def __init__(
        self,
        csv_location,
        nerf: torch.nn.Module,
        encoder_model: torch.nn.Module,
        num_perturbations=0,
        use_canonical=True,
    ):
        self.encoder = encoder_model
        self.nerf = nerf
        self.encoder.eval()
        self.nerf.eval()

        blocks, _, labels, block_qubits = get_data_from_csv(csv_location)

        self.final_features = []
        self.labels = []
        
        # --- NEW: Lists to store raw components for heuristic feature extraction ---
        self.matrices = []
        self.circuits = []
        self.other_features_list = []
        self.block_locs = []

        device = next(self.encoder.parameters()).device

        for block, label, block_loc in tqdm(
            zip(blocks, labels, block_qubits), total=len(blocks), desc="Processing Dataset"
        ):
            other_features = get_block_fv(block).to(device)

            original_unitary = block.get_unitary().numpy
            if use_canonical:
                original_unitary = canonical_unitary(original_unitary)

            # --- Process Original Unitary ---
            with torch.no_grad():
                complex_tensor = torch.from_numpy(original_unitary).to(
                    dtype=torch.cfloat, device=device
                )
                real_input_tensor = torch.stack(
                    [complex_tensor.real, complex_tensor.imag], dim=0
                ).float()

                # Add batch dimension -> nerf -> encoder
                real_input_tensor = real_input_tensor.unsqueeze(0)
                x_flat = rearrange(real_input_tensor, "b c h w -> b (c h w)")
                nerf_output = self.nerf(x_flat)
                encoded_unitary = self.encoder(nerf_output)
                encoded_unitary = encoded_unitary.squeeze(0)

            final_fv = torch.cat((encoded_unitary, other_features), dim=0)
            self.final_features.append(final_fv)
            self.labels.append(label)
            
            # --- NEW: Save original components ---
            self.matrices.append(original_unitary)
            self.circuits.append(block)  # Assuming 'block' is the BQSKit circuit representation
            self.block_locs.append(block_loc)
            self.other_features_list.append(other_features.cpu().numpy())

            # --- Process Perturbed Unitaries ---
            for _ in range(num_perturbations):
                perturbation = generate_unitary_perturbation(8, 1e-3)
                perturbed_unitary = perturbation @ original_unitary
                if use_canonical:
                    perturbed_unitary = canonical_unitary(perturbed_unitary)

                with torch.no_grad():
                    perturbed_complex = torch.from_numpy(perturbed_unitary).to(
                        dtype=torch.cfloat, device=device
                    )
                    perturbed_real_input = torch.stack(
                        [perturbed_complex.real, perturbed_complex.imag], dim=0
                    ).float()

                    # Apply the SAME logic here for consistency
                    batched_perturbed = perturbed_real_input.unsqueeze(0)
                    x_flat = rearrange(batched_perturbed, "b c h w -> b (c h w)")
                    nerf_output_perturbed = self.nerf(x_flat)
                    encoded_perturbed = self.encoder(nerf_output_perturbed).squeeze(0)

                perturbed_fv = torch.cat((encoded_perturbed, other_features), dim=0)
                self.final_features.append(perturbed_fv)
                self.labels.append(label)
                
                # --- NEW: Save perturbed components ---
                self.matrices.append(perturbed_unitary)
                self.circuits.append(block) # The underlying circuit topology stays the same
                self.block_locs.append(block_loc)
                
                self.other_features_list.append(other_features.cpu().numpy())


    def __len__(self):
        return len(self.final_features)

    def __getitem__(self, idx):
        return self.final_features[idx], self.labels[idx]


class FVDataset3QubitParallel(Dataset):
    def __init__(
        self,
        csv_location,
        nerf: torch.nn.Module,
        encoder_model: torch.nn.Module,
        num_perturbations=0,
        use_canonical=True,
    ):
        self.encoder = encoder_model
        self.nerf = nerf
        self.encoder.eval()
        self.nerf.eval()

        blocks, _, self.block_labels, _ = get_data_from_csv(csv_location)
        self.unitaries = [
            (
                canonical_unitary(block.get_unitary())
                if use_canonical
                else block.get_unitary()
            )
            for block in blocks
        ]
        self.other_fvs = [get_block_fv(block) for block in blocks]
        self.use_canonical = use_canonical
        self.group_size = num_perturbations

    def __len__(self):
        return len(self.unitaries) * self.group_size

    def __getitem__(self, idx):
        original_index = idx // self.group_size

        # 2. Get the path and label for that original data point
        label = self.block_labels[original_index]
        other_features = original_index

        original_unitary = self.unitaries[original_index]

        # 4. Check if this index corresponds to the original or a perturbation

        # Otherwise, generate a perturbation and apply it
        perturbation = generate_unitary_perturbation(8, 1e-3)
        perturbed_unitary = perturbation @ original_unitary
        if self.use_canonical:
            perturbed_unitary = canonical_unitary(perturbed_unitary)
        unitary_tensor = torch.from_numpy(perturbed_unitary).to(
            dtype=torch.cfloat, device=device
        )

        final_tensor = torch.stack(
            [unitary_tensor.real, unitary_tensor.imag], dim=0
        ).float()

        batched_perturbed = final_tensor.unsqueeze(0)
        x_flat = rearrange(batched_perturbed, "b c h w -> b (c h w)")
        nerf_output_perturbed = self.nerf(x_flat)
        encoded_perturbed = self.encoder(nerf_output_perturbed).squeeze(0)
        perturbed_fv = torch.cat((encoded_perturbed, other_features), dim=0)

        return perturbed_fv, label




def get_sequence_length_single_qubit_gate(circuit: Circuit, start_point):
    circ_dag = circuit._dag

    sequence_value = 1  # Start at 1 because current point is 2 qubit

    target_qubits = set(circuit.get_operation(start_point).location)

    successors = list(circuit.next(start_point))

    successors = [point for point in successors if point[0] - start_point[0] == 1]

    already_visited = []

    while len(successors) > 0:
        target_point = successors.pop(0)

        if target_point in already_visited:
            continue

        already_visited.append(target_point)
        target_op_loc = set(circuit.get_operation(target_point).location)

        if len(target_op_loc) >= 2:
            if target_op_loc.issubset(target_qubits):
                sequence_value += 1
                curr_successors = circuit.next(target_point)

                curr_successors = [
                    point
                    for point in curr_successors
                    if point[0] - target_point[0] == 1
                ]

                successors = successors + list(curr_successors)
            else:
                continue
        else:
            next_points = list(circuit.next(target_point))

            if len(next_points) == 0:
                continue

            next_point = next_points[0]
            next_op = circuit.get_operation(next_point)

            if len(next_op.location) > 1 and next_point[0] - target_point[0] == 1:
                successors.append(next_point)
    return sequence_value


def calc_same_qubit_gate_sequence_singleqgate(circuit: Circuit):
    circ_copy = circuit.copy()
    circ_copy.unfold_all()
    circ_dag = circ_copy._dag
    sequence_lengths = []

    for point in circ_dag.keys():
        op = circ_copy.get_operation(point)
        if len(op.location) > 1:
            sequence_lengths.append(
                get_sequence_length_single_qubit_gate(circ_copy, point)
            )
    if len(sequence_lengths) == 0:
        return 0, 0, 0, 0, 0, 0
    curr_max, curr_min, curr_mean = (
        max(sequence_lengths),
        min(sequence_lengths),
        sum(sequence_lengths) / len(sequence_lengths),
    )

    max_count = sequence_lengths.count(curr_max)
    min_count = sequence_lengths.count(curr_min)
    avg_count = sequence_lengths.count(round(curr_mean))

    return curr_max, curr_min, curr_mean, max_count, min_count, avg_count


def get_sequence_length_multi_qubit_gate(circuit: Circuit, start_point):
    circ_dag = circuit._dag

    sequence_value = 1  # Start at 1 because current point is 2 qubit

    target_qubits = set(circuit.get_operation(start_point).location)

    successors = list(circuit.next(start_point))

    successors = [point for point in successors if point[0] - start_point[0] == 1]

    already_visited = []

    while len(successors) > 0:
        target_point = successors.pop(0)

        if target_point in already_visited:
            continue

        already_visited.append(target_point)
        target_op_loc = set(circuit.get_operation(target_point).location)

        if len(target_op_loc) >= 2:
            if target_op_loc.issubset(target_qubits):
                sequence_value += 1
                curr_successors = circuit.next(target_point)

                curr_successors = [
                    point
                    for point in curr_successors
                    if point[0] - target_point[0] == 1
                ]

                successors = successors + list(curr_successors)
            else:
                curr_successors = circuit.next(target_point)

                curr_successors = [
                    point
                    for point in curr_successors
                    if (point[0] - target_point[0] == 1)
                    and any(
                        [
                            qubit in target_qubits
                            for qubit in circuit.get_operation(point).location
                        ]
                    )
                ]
                successors = successors + list(curr_successors)
        else:
            next_points = list(circuit.next(target_point))

            if len(next_points) == 0:
                continue

            next_point = next_points[0]
            next_op = circuit.get_operation(next_point)

            if len(next_op.location) > 1 and next_point[0] - target_point[0] == 1:
                successors.append(next_point)
    return sequence_value


def calc_same_qubit_gate_sequence_multiqgate(circuit: Circuit):
    circ_copy = circuit.copy()
    circ_copy.unfold_all()
    circ_dag = circ_copy._dag
    sequence_lengths = []

    for point in circ_dag.keys():
        op = circ_copy.get_operation(point)
        if len(op.location) > 1:
            sequence_lengths.append(
                get_sequence_length_multi_qubit_gate(circ_copy, point)
            )

    if len(sequence_lengths) == 0:
        return 0, 0, 0, 0, 0, 0

    curr_max, curr_min, curr_mean = (
        max(sequence_lengths),
        min(sequence_lengths),
        sum(sequence_lengths) / len(sequence_lengths),
    )

    max_count = sequence_lengths.count(curr_max)
    min_count = sequence_lengths.count(curr_min)
    avg_count = sequence_lengths.count(round(curr_mean))

    return curr_max, curr_min, curr_mean, max_count, min_count, avg_count

