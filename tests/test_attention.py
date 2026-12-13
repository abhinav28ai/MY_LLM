
import unittest
import torch

from src.model.attention import Attention


class TestAttention(unittest.TestCase):

    def setUp(self):
        self.embedding_dim = 32
        self.block_size = 8

        self.attention = Attention(
            self.embedding_dim,
            self.block_size
        )

        self.x = torch.randn(4, 8, 32)

    def test_output_shape(self):
        output = self.attention(self.x)

        self.assertEqual(output.shape, (4, 8, 32))

    def test_causal_mask(self):
        mask = self.attention.mask

        upper_triangle = torch.triu(
            mask,
            diagonal=1
        )

        self.assertTrue(torch.all(upper_triangle == 0))

    def test_future_attention_weights_are_zero(self):
        with torch.no_grad():
            Q = self.attention.q(self.x)
            K = self.attention.k(self.x)

            scores = Q @ K.transpose(-2, -1)
            scores = scores / (self.embedding_dim ** 0.5)

            scores = scores.masked_fill(
                self.attention.mask == 0,
                float("-inf")
            )

            weights = torch.softmax(scores, dim=-1)

            future_weights = torch.triu(
                weights,
                diagonal=1
            )

            self.assertTrue(
                torch.all(future_weights == 0)
            )

    def test_output_has_no_nan_or_infinity(self):
        output = self.attention(self.x)

        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
