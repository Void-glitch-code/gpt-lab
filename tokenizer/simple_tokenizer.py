
import re
from typing import Iterable


class SimpleTokenizer:
    """
    A basic vocabulary-based tokenizer.

    Features:
    - Regex-based token splitting
    - Text-to-token-ID encoding
    - Token-ID-to-text decoding
    - Unknown-token handling
    - Reversible whitespace and punctuation preservation
    """

    UNK_TOKEN = "<|unk|>"
    EOS_TOKEN = "<|endoftext|>"

    # Words, punctuation, and whitespace are separate tokens.
    TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]|\s+")

    def __init__(self, vocabulary: Iterable[str]):
        if isinstance(vocabulary, str):
            raise TypeError("Vocabulary must be an iterable of tokens, not a string.")

        tokens = list(vocabulary)

        if not all(isinstance(token, str) for token in tokens):
            raise TypeError("Every vocabulary entry must be a string.")

        if any(token == "" for token in tokens):
            raise ValueError("Vocabulary cannot contain empty tokens.")

        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary contains duplicate tokens.")

        # Reserve special tokens at the beginning.
        ordered_tokens = [self.UNK_TOKEN, self.EOS_TOKEN]

        for token in tokens:
            if token not in ordered_tokens:
                ordered_tokens.append(token)

        self.str_to_int = {
            token: index
            for index, token in enumerate(ordered_tokens)
        }

        self.int_to_str = {
            index: token
            for token, index in self.str_to_int.items()
        }

    def tokenize(self, text: str) -> list[str]:
        """Split text into words, punctuation, and whitespace."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        return self.TOKEN_PATTERN.findall(text)

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs."""
        tokens = self.tokenize(text)

        return [
            self.str_to_int.get(token, self.str_to_int[self.UNK_TOKEN])
            for token in tokens
        ]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Convert token IDs back into text."""
        if isinstance(token_ids, (str, bytes)):
            raise TypeError("Token IDs must be an iterable of integers.")

        decoded_tokens = []

        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("Every token ID must be an integer.")

            if token_id not in self.int_to_str:
                raise ValueError(f"Invalid token ID: {token_id}")

            token = self.int_to_str[token_id]

            if token in (self.UNK_TOKEN, self.EOS_TOKEN):
                raise ValueError(
                    f"Cannot reconstruct original text from special token: {token}"
                )

            decoded_tokens.append(token)

        return "".join(decoded_tokens)

    def vocab_size(self) -> int:
        """Return the total vocabulary size."""
        return len(self.str_to_int)
