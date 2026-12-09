import torch
from torch import nn, Tensor
from typing import Sequence


class BinaryClassifier(nn.Module):
    """
    A simple MLP for binary classification.

    Args:
        input_dim (int): The size of the input feature vector.
        hidden_dims (Sequence[int]): A sequence of hidden layer dimensions.
        dropout (float): Dropout probability for regularization.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())  # A common activation function
            layers.append(nn.BatchNorm1d(h_dim))  # Helps stabilize training
            layers.append(nn.Dropout(p=dropout))
            in_dim = h_dim

        # The final output layer has a single neuron for the binary logit
        layers.append(nn.Linear(in_dim, 1))

        self.model = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """
        Performs a forward pass.

        Args:
            x (Tensor): Input feature vector of shape (batch_size, input_dim).

        Returns:
            Tensor: Output logits of shape (batch_size, 1).
        """
        return self.model(x)
