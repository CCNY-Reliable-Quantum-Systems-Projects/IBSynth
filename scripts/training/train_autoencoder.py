import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import the classes from your other files
from IBSynth.ml.autoencoder import UnitaryAutoencoder
from IBSynth.ml.data import UnitaryDataset3Qubit

if __name__ == "__main__":
    # --- 1. Training Configuration ---
    NUM_QUBITS = 3
    LATENT_DIM = 32
    NERF_DIM = 4
    HIDDEN_DIMS = [1024, 512, 512, 256, 256, 128]
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 64
    NUM_EPOCHS = 100
    NUM_PERTURBATIONS = 3  # Number of perturbed versions per original unitary
    CSV_PATH = "data/dataset_multi/data.csv"  # Path to your CSV file

    # --- 2. Setup Device, Model, Data, Loss, and Optimizer ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize the Autoencoder
    model = UnitaryAutoencoder(
        num_qubits=NUM_QUBITS,
        latent_dim=LATENT_DIM,
        nerf_dim=NERF_DIM,
        hidden_dims=HIDDEN_DIMS,
        dropout=0.1,
    ).to(device)

    # Initialize the Dataset and DataLoader
    # The dataset will now return tensors of shape (2, 8, 8)
    dataset = UnitaryDataset3Qubit(
        csv_location=CSV_PATH, num_perturbations=NUM_PERTURBATIONS
    )
    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        # Use multiple workers if data loading is slow
    )

    # Define the Loss Function (Mean Squared Error is common for reconstruction)
    loss_fn = nn.MSELoss()

    # Define the Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- 3. The Training Loop ---
    print("Starting autoencoder training...")
    for epoch in range(NUM_EPOCHS):
        model.train()  # Set the model to training mode
        total_loss = 0.0

        # Use tqdm for a nice progress bar
        for original_unitaries, _ in tqdm(
            data_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}"
        ):

            # Move data to the selected device
            original_unitaries = original_unitaries.to(device)

            # --- Forward Pass ---
            reconstructed_unitaries = model(original_unitaries)

            # --- Calculate Loss ---
            loss = loss_fn(reconstructed_unitaries, original_unitaries)

            # --- Backward Pass and Optimization ---
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Print average loss for the epoch
        avg_loss = total_loss / len(data_loader)
        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} - Average Reconstruction Loss: {avg_loss:.6f}"
        )

    print("\nTraining finished!")

    # --- 4. Save the Trained Model (optional) ---
    torch.save(model.state_dict(), "unitary_autoencoder1.pth")
    print("Trained model saved to unitary_autoencoder.pth")
