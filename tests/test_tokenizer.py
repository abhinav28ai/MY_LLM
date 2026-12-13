
import unittest

from src.tokenizer import CharTokenizer


class TestCharTokenizer(unittest.TestCase):

    def setUp(self):
        self.text = "hello world"
        self.tokenizer = CharTokenizer(self.text)

    def test_vocabulary_size(self):
        self.assertEqual(self.tokenizer.vocab_size, len(set(self.text)))

    def test_character_to_integer_mapping(self):
        self.assertEqual(self.tokenizer.stoi["h"], 3)
    def test_encode(self):
        encoded = self.tokenizer.encode("hello")
        self.assertEqual(len(encoded), 5)

    def test_decode(self):
        encoded = self.tokenizer.encode("hello")
        decoded = self.tokenizer.decode(encoded)
        self.assertEqual(decoded, "hello")

    def test_encode_decode_roundtrip(self):
        encoded = self.tokenizer.encode(self.text)
        decoded = self.tokenizer.decode(encoded)
        self.assertEqual(decoded, self.text)


if __name__ == "__main__":
    unittest.main()
