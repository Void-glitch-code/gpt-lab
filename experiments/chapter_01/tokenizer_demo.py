
from tokenizer.simple_tokenizer import SimpleTokenizer


def main():
    corpus = (
        "The cat sat on the mat. "
        "The dog sat beside the cat. "
        "Language models learn patterns from text."
    )

    # Build vocabulary from the corpus.
    tokens = SimpleTokenizer.TOKEN_PATTERN.findall(corpus)
    vocabulary = sorted(set(tokens))

    tokenizer = SimpleTokenizer(vocabulary)

    sample_text = "The cat sat on the mat."

    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded)

    print("Original text:", repr(sample_text))
    print("Tokens:", tokenizer.tokenize(sample_text))
    print("Encoded IDs:", encoded)
    print("Decoded text:", repr(decoded))
    print("Vocabulary size:", tokenizer.vocab_size())

    # Test unknown-token handling.
    unknown_text = "The elephant sat."
    unknown_ids = tokenizer.encode(unknown_text)

    print("\nUnknown-token demonstration:")
    print("Input:", repr(unknown_text))
    print("Encoded IDs:", unknown_ids)
    print(
        "Unknown token ID:",
        tokenizer.str_to_int[SimpleTokenizer.UNK_TOKEN]
    )

    # Verify that known vocabulary text is reconstructed exactly.
    assert decoded == sample_text

    print("\nBasic demonstration passed!")


if __name__ == "__main__":
    main()
