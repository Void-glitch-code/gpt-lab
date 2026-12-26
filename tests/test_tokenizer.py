
import unittest

from tokenizer.simple_tokenizer import SimpleTokenizer


class TestSimpleTokenizer(unittest.TestCase):

    def setUp(self):
        vocabulary = [
            "Hello",
            "world",
            "!",
            " ",
            ",",
        ]
        self.tokenizer = SimpleTokenizer(vocabulary)

    def test_encode_decode_round_trip(self):
        text = "Hello, world!"

        encoded = self.tokenizer.encode(text)
        decoded = self.tokenizer.decode(encoded)

        self.assertEqual(decoded, text)

    def test_unknown_token_handling(self):
        encoded = self.tokenizer.encode("Hello elephant!")

        unk_id = self.tokenizer.str_to_int[
            SimpleTokenizer.UNK_TOKEN
        ]

        self.assertIn(unk_id, encoded)

    def test_empty_string(self):
        self.assertEqual(self.tokenizer.encode(""), [])
        self.assertEqual(self.tokenizer.decode([]), "")

    def test_special_tokens_exist(self):
        self.assertIn(
            SimpleTokenizer.UNK_TOKEN,
            self.tokenizer.str_to_int
        )

        self.assertIn(
            SimpleTokenizer.EOS_TOKEN,
            self.tokenizer.str_to_int
        )

    def test_duplicate_vocabulary_rejected(self):
        with self.assertRaises(ValueError):
            SimpleTokenizer(["hello", "hello"])

    def test_invalid_token_id_rejected(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([9999])

    def test_invalid_input_type_rejected(self):
        with self.assertRaises(TypeError):
            self.tokenizer.encode(123)

    def test_invalid_token_id_type_rejected(self):
        with self.assertRaises(TypeError):
            self.tokenizer.decode(["1"])

    def test_whitespace_preserved(self):
        tokenizer = SimpleTokenizer([
            "Hello",
            "world",
            "!",
            "   ",
            "\n",
        ])

        text = "Hello   world!\n"

        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        self.assertEqual(decoded, text)


if __name__ == "__main__":
    unittest.main()
