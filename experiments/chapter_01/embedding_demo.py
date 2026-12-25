
import torch

from embeddings.token_embedding import TokenEmbedding


def main():
    vocab_size = 100
    embedding_dim = 16

    embedding_layer = TokenEmbedding(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim
    )

    # Two sequences, each containing four token IDs.
    token_ids = torch.tensor([
        [12, 45, 78, 23],
        [34, 56, 11, 90]
    ])

    embeddings = embedding_layer(token_ids)

    print("Input shape:", token_ids.shape)
    print("Output shape:", embeddings.shape)
    print("\nFirst token embedding:")
    print(embeddings[0, 0])


if __name__ == "__main__":
    main()
