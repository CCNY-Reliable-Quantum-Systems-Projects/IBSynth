import numpy as np

def generate_unitary_perturbation(dim: int, epsilon: float) -> np.ndarray:
    """
    Generates a random unitary perturbation by embedding a U3 gate into an
    identity matrix, based on the logic from the UnitaryPerturbation class.

    This creates a unitary matrix that is "sparse" in its action, only
    affecting a randomly chosen 2D subspace.

    Args:
        dim (int): The dimension of the unitary matrix (e.g., 2**num_qubits).
        epsilon (float): Controls the magnitude of the perturbation.

    Returns:
        np.ndarray: A complex-valued unitary matrix of shape (dim, dim).
    """
    # 1. Generate three small random parameters for the U3 gate
    # This corresponds to the random_params() method
    theta, phi, lamb = tuple([epsilon * np.random.randn() for _ in range(3)])

    # 2. Calculate the elements of the 2x2 U3 gate
    u3_11 = np.cos(theta / 2)
    u3_12 = -np.exp(1j * lamb) * np.sin(theta / 2)
    u3_21 = np.exp(1j * phi) * np.sin(theta / 2)
    u3_22 = np.exp(1j * (lamb + phi)) * np.cos(theta / 2)

    # 3. Randomly choose two distinct indices to define a 2D subspace
    a, b = np.random.choice(dim, 2, replace=False)

    # 4. Create a dim x dim identity matrix
    perturbation_matrix = np.eye(dim, dtype=np.complex128)

    # 5. Embed the U3 gate elements into the identity matrix
    perturbation_matrix[a, a] = u3_11
    perturbation_matrix[a, b] = u3_12
    perturbation_matrix[b, a] = u3_21
    perturbation_matrix[b, b] = u3_22
    
    return perturbation_matrix