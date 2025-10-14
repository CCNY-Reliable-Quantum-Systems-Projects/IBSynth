from typing import Sequence
import torch
from torch import nn, Tensor
from einops import rearrange
from torch import cos, sin, stack, tensor, pi


# We will reuse your NeRFEmbedding class as it is
class NeRFEmbedding(nn.Module):
    """Encodes scalar values into a higher-dimensional space."""

    def __init__(self, L: int) -> None:
        super().__init__()
        self.L = L
        # Create the frequency vector (not a parameter)
        self.register_buffer(
            "_emb_vec",
            tensor([pi * 2**i for i in range(L)], requires_grad=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x shape: (batch_size, num_features)
        # Reshape for broadcasting with the embedding vector
        x_emb = x.unsqueeze(-1) * self._emb_vec

        # Compute sine and cosine embeddings
        sin_emb = sin(x_emb)
        cos_emb = cos(x_emb)

        # Interleave sin and cos and reshape
        # Output shape: (batch_size, num_features * 2 * L)
        embedded = torch.cat([sin_emb, cos_emb], dim=-1)
        return rearrange(embedded, "b d l -> b (d l)")


class UnitaryAutoencoder(nn.Module):
    """
    An autoencoder for unitary matrices using NeRF positional embeddings.

    Args:
        num_qubits (int): The number of qubits, determining the matrix size (2**num_qubits).
        latent_dim (int): The dimension of the compressed latent space.
        nerf_dim (int): The dimension of the NeRF positional embedding. If 0,
                        the embedding is not used.
        hidden_dims (Sequence[int]): Dimensions of the hidden layers for both
                                     encoder and decoder.
        dropout (float): Dropout probability for regularization.
    """

    def __init__(
        self,
        num_qubits: int,
        latent_dim: int,
        nerf_dim: int,
        hidden_dims: Sequence[int],
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_qubits = num_qubits
        self.matrix_dim = 2**self.num_qubits

        # The input is a complex matrix (real and imaginary parts) flattened
        original_input_dim = 2 * (self.matrix_dim**2)

        # Calculate the dimension after NeRF embedding
        if nerf_dim > 0:
            self.nerf = NeRFEmbedding(nerf_dim)
            encoder_input_dim = original_input_dim * 2 * nerf_dim
        else:
            self.nerf = None
            encoder_input_dim = original_input_dim

        # --- 🧱 Encoder Definition ---
        encoder_layers = []
        in_dim = encoder_input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(in_dim, h_dim))
            encoder_layers.append(nn.GELU())
            encoder_layers.append(nn.Dropout(p=dropout))
            in_dim = h_dim
        # Final layer to the latent space
        encoder_layers.append(nn.Linear(in_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # --- 🧱 Decoder Definition ---
        # The decoder architecture mirrors the encoder
        decoder_layers = []
        in_dim = latent_dim
        # Reverse hidden dimensions for the decoder
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(in_dim, h_dim))
            decoder_layers.append(nn.GELU())
            decoder_layers.append(nn.Dropout(p=dropout))
            in_dim = h_dim
        # Final layer to reconstruct the original flattened matrix
        decoder_layers.append(nn.Linear(in_dim, original_input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: Tensor) -> Tensor:
        """
        Performs a full autoencoding pass: encode and then decode.

        Args:
            x (Tensor): Input tensor representing a batch of complex matrices.
                        Expected shape: (batch_size, 2, matrix_dim, matrix_dim).

        Returns:
            Tensor: Reconstructed tensor with the same shape as the input.
        """
        # --- Encoding Pass ---
        # 1. Flatten the real and imaginary parts
        # Input shape: (B, 2, D, D) -> (B, 2*D*D)
        x_flat = rearrange(x, "b c h w -> b (c h w)")

        # 2. Apply NeRF embedding if configured
        if self.nerf:
            x_embedded = self.nerf(x_flat)
        else:
            x_embedded = x_flat

        # 3. Pass through the encoder to get the latent representation
        latent_vector = self.encoder(x_embedded)

        # --- Decoding Pass ---
        # 1. Pass the latent vector through the decoder
        reconstructed_flat = self.decoder(latent_vector)

        # 2. Reshape the output back to the original matrix form
        # Output shape: (B, 2*D*D) -> (B, 2, D, D)
        reconstructed_matrix = rearrange(
            reconstructed_flat,
            "b (c h w) -> b c h w",
            c=2,
            h=self.matrix_dim,
            w=self.matrix_dim,
        )

        return reconstructed_matrix
