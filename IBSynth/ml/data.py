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
    print(base_dataset_dir)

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
                    {"path": full_path, "best_reward": -float("inf"), "action": 0}
                )

            idx = circuit_to_idx_map[full_path]
            current_reward = float(row[8])

            if current_reward > temp_data[idx]["best_reward"]:
                if row[1].strip() in ["LEAP", "Qsearch"] and current_reward > 0:
                    temp_data[idx]["action"] = 1
                    temp_data[idx]["best_reward"] = current_reward
                else:
                    temp_data[idx]["action"] = 0
                    temp_data[idx]["best_reward"] = 0.0
    print("Filter dataset:")
    blocks = []
    for item in tqdm(temp_data):
        path = item["path"]
        if os.path.exists(path):
            subcirc = Circuit.from_file(path)
            if subcirc.num_qudits == 3:
                locs.append(path)
                blocks.append(subcirc)
                actions.append(item["action"])

    return blocks, locs, actions



def get_block_fv(block: Circuit):
    # (
    #     sequence_singleqgate_max,
    #     sequence_singleqgate_min,
    #     sequence_singleqgate_mean,
    #     sequence_singleqgate_max_count,
    #     sequence_singleqgate_min_count,
    #     sequence_singleqgate_mean_count,
    # ) = calc_same_qubit_gate_sequence_singleqgate(block)
    # (
    #     sequence_multiqgate_max,
    #     sequence_multiqgate_min,
    #     sequence_multiqgate_mean,
    #     sequence_multiqgate_max_count,
    #     sequence_multiqgate_min_count,
    #     sequence_multiqgate_mean_count,
    # ) = calc_same_qubit_gate_sequence_multiqgate(block)

    # if XGate() in block.gate_set:
    #     x_gates = block.gate_counts[XGate()]
    # else:
    #     x_gates = 0

    return torch.tensor([count_large_gates(block)], dtype=torch.float32, device=device)

    # return torch.tensor([count_large_gates(block), sequence_singleqgate_max, sequence_singleqgate_max_count, sequence_multiqgate_mean, sequence_multiqgate_max_count], dtype=torch.float32, device=device)




class UnitaryDataset3Qubit(Dataset):
    def __init__(self, csv_location, num_perturbations=0, use_canonical=True):
        self.blocks, self.block_paths, self.block_labels = get_data_from_csv(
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
        print(f"Len block paths: {len(self.block_paths)}")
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
        # # 1. Determine the index of the original data point
        # original_index = idx // self.group_size

        # # 2. Get the path and label for that original data point
        # label = self.block_labels[original_index]

        # # 3. Load the original circuit object from its path
        # # original_circuit = Circuit.from_file(block_path)

        # original_unitary = self.unitaries[original_index]

        # # 4. Check if this index corresponds to the original or a perturbation
        # is_original = (idx % self.group_size) == 0

        # if is_original:
        #     # If it's the first item in the group, return the original
        #     unitary_tensor = torch.from_numpy(original_unitary).to(dtype=torch.cfloat, device=device)
        # else:
        #     # Otherwise, generate a perturbation and apply it
        #     perturbation = generate_unitary_perturbation(8, 1e-3)
        #     perturbed_unitary = perturbation @ original_unitary
        #     if self.use_canonical:
        #         perturbed_unitary = canonical_unitary(perturbed_unitary)
        #     unitary_tensor = torch.from_numpy(perturbed_unitary).to(dtype=torch.cfloat, device=device)

        # final_tensor = torch.stack([unitary_tensor.real, unitary_tensor.imag], dim=0).float()

        # return final_tensor, label


# class FVDataset3Qubit(Dataset):
#     def __init__(self, csv_location, encoder_model: torch.nn.Module, num_perturbations = 0, use_canonical = True):
#         self.block_paths, self.block_labels = get_data_from_csv(csv_location)
#         self.num_perturbations = num_perturbations
#         self.group_size = 1 + self.num_perturbations
#         self.encoder = encoder_model

#         self.use_canonical = use_canonical

#         self.encoder.eval()
#         for param in self.encoder.parameters():
#             param.requires_grad = False

#     def __len__(self):
#         return len(self.block_paths) * self.group_size

#     def __getitem__(self, idx):
#         # 1. & 2. Get path and label (your existing code)
#         original_index = idx // self.group_size
#         block_path = self.block_paths[original_index]
#         label = self.block_labels[original_index]

#         # 3. Load the original circuit
#         original_circuit = Circuit.from_file(block_path)
#         original_unitary = original_circuit.get_unitary().numpy()
#         if self.use_canonical:
#             original_unitary = canonical_unitary(original_unitary)

#         # 4. Determine the unitary to be encoded (original or perturbed)
#         is_original = (idx % self.group_size) == 0
#         if is_original:
#             unitary_to_encode = original_unitary
#         else:
#             perturbation = generate_unitary_perturbation(8, 1e-3)
#             unitary_to_encode = perturbation @ original_unitary

#         # 5. Get the first part of the feature vector from the encoder
#         with torch.no_grad(): # Ensure no gradients are computed for the encoder
#             unitary_tensor = torch.from_numpy(unitary_to_encode).to(dtype=torch.cfloat, device=device)
#             # Ensure the input is batched (B, H, W) for the encoder
#             encoded_unitary = self.encoder(unitary_tensor.unsqueeze(0)).squeeze(0)

#         # 6. Get the second part of the feature vector from your other method
#         other_features = get_block_fv(original_circuit)

#         # 7. ✨ Combine them into a final feature vector
#         final_feature_vector = torch.cat((other_features, encoded_unitary), dim=0)

#         return final_feature_vector, label


# class FVDataset3Qubit(Dataset):
#     def __init__(self, csv_location, nerf: torch.nn.Module, encoder_model: torch.nn.Module, num_perturbations=0, use_canonical=True):
#         self.encoder = encoder_model
#         self.encoder.eval()
#         nerf.eval()

#         blocks, _, labels = get_data_from_csv(csv_location)

#         self.final_features = []
#         self.labels = []

#         device = next(self.encoder.parameters()).device
#         print(f"Dataset processing started. Moving data to device: {device}")

#         for block, label in zip(blocks, labels):
#             other_features = get_block_fv(block).to(device)

#             original_unitary = block.get_unitary().numpy
#             if use_canonical:
#                 original_unitary = canonical_unitary(original_unitary)

#             with torch.no_grad():
#                 # 1. Create the complex tensor
#                 complex_tensor = torch.from_numpy(original_unitary).to(dtype=torch.cfloat, device=device)

#                 # 2. FIX: Convert to a 2-channel real tensor <---
#                 real_input_tensor = torch.stack([complex_tensor.real, complex_tensor.imag], dim=0).float()

#                 # 3. Pass the REAL tensor to the encoder
#                 real_input_tensor = nerf(real_input_tensor)
#                 encoded_unitary = self.encoder(real_input_tensor).squeeze(0)

#             final_fv = torch.cat((encoded_unitary, other_features), dim=0)
#             self.final_features.append(final_fv)
#             self.labels.append(label)

#             for _ in range(num_perturbations):
#                 perturbation = generate_unitary_perturbation(8, 1e-3)
#                 perturbed_unitary = perturbation @ original_unitary
#                 if use_canonical:
#                     perturbed_unitary = canonical_unitary(perturbed_unitary)

#                 with torch.no_grad():
#                     # 1. Create the complex tensor for the perturbation
#                     perturbed_complex = torch.from_numpy(perturbed_unitary).to(dtype=torch.cfloat, device=device)

#                     # 2. FIX: Convert it to a 2-channel real tensor too <---
#                     perturbed_real_input = torch.stack([perturbed_complex.real, perturbed_complex.imag], dim=0).float()

#                     # 3. Pass the REAL tensor to the encoder
#                     encoded_perturbed = self.encoder(perturbed_real_input.unsqueeze(0)).squeeze(0)

#                 perturbed_fv = torch.cat((encoded_perturbed, other_features), dim=0)
#                 self.final_features.append(perturbed_fv)
#                 self.labels.append(label)

#         print("Dataset processing finished.")

#     def __len__(self):
#         return len(self.final_features)

#     def __getitem__(self, idx):
#         return self.final_features[idx], self.labels[idx]

# In QOptML/NN_v2/data.py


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

        blocks, _, labels = get_data_from_csv(csv_location)

        self.final_features = []
        self.labels = []

        device = next(self.encoder.parameters()).device
        print(f"Dataset processing started. Moving data to device: {device}")

        for block, label in tqdm(
            zip(blocks, labels), total=len(blocks), desc="Processing Dataset"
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
                # batched_tensor = real_input_tensor.unsqueeze(0) # Shape: [1, 2, 8, 8]
                real_input_tensor = real_input_tensor.unsqueeze(0)
                x_flat = rearrange(real_input_tensor, "b c h w -> b (c h w)")
                nerf_output = self.nerf(x_flat)
                encoded_unitary = self.encoder(nerf_output)
                encoded_unitary = encoded_unitary.squeeze(0)

            final_fv = torch.cat((encoded_unitary, other_features), dim=0)
            self.final_features.append(final_fv)
            self.labels.append(label)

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

        print("Dataset processing finished.")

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

        blocks, _, self.block_labels = get_data_from_csv(csv_location)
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
        # 3. Load the original circuit object from its path
        # original_circuit = Circuit.from_file(block_path)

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
        # print(op.location)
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
        # print(op.location)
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

