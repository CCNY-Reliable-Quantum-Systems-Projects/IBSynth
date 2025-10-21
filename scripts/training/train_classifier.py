import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split, TensorDataset
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Import your project's necessary classes
from IBSynth.ml.autoencoder import UnitaryAutoencoder
from IBSynth.ml.data import FVDataset3Qubit
from IBSynth.ml.decision import BinaryClassifier

if __name__ == "__main__":

    # --- 1. Configuration ---
    # Autoencoder Config (must match the saved model)
    AE_NUM_QUBITS = 3
    AE_LATENT_DIM = 32
    AE_NERF_DIM = 4
    AE_HIDDEN_DIMS = [1024, 512, 512, 256, 256, 128]

    # Classifier Config
    CLASSIFIER_HIDDEN_DIMS = [256, 128, 128, 64, 64, 32, 16, 8, 4]

    # Training Config
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 128
    NUM_EPOCHS = 250
    CSV_PATH = "data/dataset_multi/data.csv"
    AUTOENCODER_WEIGHTS_PATH = "models/autoencoder/unitary_autoencoder1.pth"
    CLASSIFIER_SAVE_PATH = "binary_classifier2.pth"

    OTHER_FEATURES_DIM = 1
    CLASSIFIER_INPUT_DIM = AE_LATENT_DIM + OTHER_FEATURES_DIM

    # --- 2. Setup Device and Load Models ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    autoencoder = UnitaryAutoencoder(
        num_qubits=AE_NUM_QUBITS,
        latent_dim=AE_LATENT_DIM,
        nerf_dim=AE_NERF_DIM,
        hidden_dims=AE_HIDDEN_DIMS,
        dropout=0.1,
    )
    autoencoder.load_state_dict(
        torch.load(AUTOENCODER_WEIGHTS_PATH, map_location=device)
    )
    encoder = autoencoder.encoder.to(device)
    encoder.eval()
    nerf = autoencoder.nerf.to(device)
    nerf.eval()
    print("Pre-trained encoder loaded successfully.")

    classifier = BinaryClassifier(
        input_dim=CLASSIFIER_INPUT_DIM, hidden_dims=CLASSIFIER_HIDDEN_DIMS
    ).to(device)

    # --- 3. Prepare Data ---
    full_dataset = FVDataset3Qubit(
        csv_location=CSV_PATH, nerf=nerf, encoder_model=encoder, num_perturbations=0
    )

    train_size = int(0.8 * len(full_dataset))
    val_size = int(0.1 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    print(
        f"Dataset split: {len(train_dataset)} train, {len(val_dataset)} validation, {len(test_dataset)} test samples."
    )

    print("Fitting StandardScaler on training data...")
    train_features_list = [train_dataset[i][0] for i in range(len(train_dataset))]
    train_features_tensor = torch.stack(train_features_list)

    scaler = StandardScaler()
    scaler.fit(train_features_tensor.cpu().numpy())
    print("Scaler fitted.")

    def create_scaled_dataset(subset, scaler):
        features_list = [subset[i][0] for i in range(len(subset))]
        labels_list = [subset[i][1] for i in range(len(subset))]
        features_tensor = torch.stack(features_list)
        labels_tensor = torch.tensor(labels_list)
        scaled_features_np = scaler.transform(features_tensor.cpu().numpy())
        scaled_features_tensor = torch.from_numpy(scaled_features_np).float()
        return TensorDataset(scaled_features_tensor, labels_tensor)

    scaled_train_dataset = create_scaled_dataset(train_dataset, scaler)
    scaled_val_dataset = create_scaled_dataset(val_dataset, scaler)
    scaled_test_dataset = create_scaled_dataset(test_dataset, scaler)

    train_loader = DataLoader(
        scaled_train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        scaled_val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )
    test_loader = DataLoader(
        scaled_test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )

    print("Calculating class weights for imbalanced dataset...")

    # Access the labels from your training dataset
    train_labels = scaled_train_dataset.tensors[1]

    # Count the number of samples for each class
    num_class_0 = (train_labels == 0).sum().item()
    num_class_1 = (train_labels == 1).sum().item()

    # Calculate the weight for the positive class (class 1)
    pos_weight_value = num_class_0 / num_class_1
    pos_weight = torch.tensor([pos_weight_value], device=device)

    print(
        f"Dataset contains {num_class_0} samples of class 0 and {num_class_1} samples of class 1."
    )
    print(f"Positive class weight calculated as: {pos_weight_value:.2f}")
    # --------------------------------------------------

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(classifier.parameters(), lr=LEARNING_RATE)

    # --- 5. Training Loop ---
    print("Starting classifier training...")

    best_val_loss = float("inf")
    # --------------------------------------------------------------------------

    for epoch in range(NUM_EPOCHS):
        # --- Training Phase (unchanged) ---
        classifier.train()
        total_loss, correct_predictions, total_samples = 0, 0, 0
        for features, labels in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Train]"
        ):
            features, labels = features.to(device), labels.to(device).float().unsqueeze(
                1
            )
            outputs = classifier(features)
            loss = loss_fn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
        train_loss = total_loss / len(train_loader)
        train_acc = correct_predictions / total_samples
        print(
            f"Epoch {epoch + 1} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
        )

        classifier.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(
                    device
                ).float().unsqueeze(1)
                outputs = classifier(features)
                val_loss += loss_fn(outputs, labels).item()
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        val_loss_avg = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        print(
            f"Epoch {epoch + 1} | Val Loss:   {val_loss_avg:.4f} | Val Acc:   {val_acc:.4f}"
        )

        if val_loss_avg < best_val_loss:
            best_val_loss = val_loss_avg
            torch.save(classifier.state_dict(), CLASSIFIER_SAVE_PATH)

            # Also save the scaler, as it's tied to the best model
            scaler_path = os.path.splitext(CLASSIFIER_SAVE_PATH)[0] + ".joblib"
            joblib.dump(scaler, scaler_path)

            print(
                f"🎉 New best model saved at epoch {epoch + 1} with validation loss: {best_val_loss:.4f}"
            )

    print("\nTraining finished!")

    # --- 6. Final Test on Holdout Set ---
    print("\n--- Starting Final Evaluation on Test Set ---")

    print(f"Loading best model from {CLASSIFIER_SAVE_PATH} for final testing.")
    classifier.load_state_dict(torch.load(CLASSIFIER_SAVE_PATH, map_location=device))

    classifier.eval()

    all_labels, all_predictions = [], []
    with torch.no_grad():
        for features, labels in tqdm(test_loader, desc="Testing"):
            features, labels = features.to(device), labels.to(device).float().unsqueeze(
                1
            )
            outputs = classifier(features)
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    test_accuracy = np.mean(all_labels == all_predictions)
    print(f"\nFinal Test Accuracy of Best Model: {test_accuracy:.4f}")

    print("Generating Confusion Matrix...")
    cm = confusion_matrix(all_labels, all_predictions)
    print("Confusion Matrix:")
    print(cm)

    display_labels = ["Class 0", "Class 1"]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix on Test Set")
    plt.show()

    print("\nEvaluation complete.")
