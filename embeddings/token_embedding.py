
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Converts token IDs into learnable embedding vectors.
    """

    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dtype not in (
            torch.int32,
            torch.int64
        ):
            raise TypeError("Token IDs must be integer tensors.")

        if token_ids.numel() > 0:
            if token_ids.min().item() < 0:
                raise ValueError("Token IDs cannot be negative.")

            if token_ids.max().item() >= self.embedding.num_embeddings:
                raise ValueError("Token ID exceeds vocabulary size.")

        return self.embedding(token_ids)
