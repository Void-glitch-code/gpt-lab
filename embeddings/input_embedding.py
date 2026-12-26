
import torch
import torch.nn as nn

from embeddings.token_embedding import TokenEmbedding
from embeddings.positional_embedding import PositionalEmbedding


class InputEmbedding(nn.Module):
    """
    Combines token embeddings and positional embeddings.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        max_seq_len: int
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim
        )

        self.positional_embedding = PositionalEmbedding(
            max_seq_len=max_seq_len,
            embedding_dim=embedding_dim
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.positional_embedding(token_vectors)

        return token_vectors + position_vectors
