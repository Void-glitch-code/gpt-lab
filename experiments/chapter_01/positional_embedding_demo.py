import torch 
from embeddings.input_embedding import InputEmbedding


def main():
    vocab_size = 100
    embedding_dim = 16
    max_seq_len = 32

    input_embedding = InputEmbedding(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_seq_len=max_seq_len
    )

    token_ids = torch.tensor([
        [12, 45, 78, 23],
        [34, 56, 11, 90]
    ])

    output = input_embedding(token_ids)

    print("Token IDs shape:", token_ids.shape)
    print("Combined embedding shape:", output.shape)

    print("\nFirst token representation:")
    print(output[0, 0])

    print("\nSecond token representation:")
    print(output[0, 1])

    assert output.shape == (2, 4, 16)
    # Same token at different positions
    same_token_ids = torch.tensor([[12, 12]])

    same_token_output = input_embedding(same_token_ids)

    first_position = same_token_output[0, 0]
    second_position = same_token_output[0, 1]

    print("\nSame token at different positions:")
    print("First position:", first_position)
    print("Second position:", second_position)

    assert not torch.allclose(first_position, second_position)

    print("\nPositional embedding experiment passed!")


if __name__ == "__main__":
    main()