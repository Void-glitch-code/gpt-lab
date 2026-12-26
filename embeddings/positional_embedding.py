
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(self, max_seq_len: int, embedding_dim: int):
        super().__init__()

        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

        self.max_seq_len = max_seq_len
        self.embedding_dim = embedding_dim

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embedding_dim
        )

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:

        if not isinstance(token_embeddings, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if token_embeddings.ndim != 3:
            raise ValueError("Expected a 3D tensor.")

        if token_embeddings.shape[-1] != self.embedding_dim:
            raise ValueError("Embedding dimension mismatch.")

        seq_len = token_embeddings.shape[1]

        if seq_len == 0 or seq_len > self.max_seq_len:
            raise ValueError("Invalid sequence length.")

        positions = torch.arange(
            seq_len,
            device=token_embeddings.device
        )

        position_vectors = self.position_embedding(positions)

        return position_vectors.unsqueeze(0)
