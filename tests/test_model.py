
import unittest
import torch

from src.model.embeddings import Embedding
from src.model.multi_head_attention import MultiHeadAttention
from src.model.feed_forward import FeedForward
from src.model.transformer_block import TransformerBlock
from src.model.gpt_model import GPTLanguageModel


class TestModelComponents(unittest.TestCase):

    def setUp(self):
        self.batch_size = 4
        self.sequence_length = 8
        self.vocab_size = 65
        self.embedding_dim = 32
        self.block_size = 8
        self.num_heads = 4
        self.hidden_dim = 128

        self.x = torch.randn(
            self.batch_size,
            self.sequence_length,
            self.embedding_dim
        )

    def test_embedding_output_shape(self):
        layer = Embedding(
            self.vocab_size,
            self.embedding_dim,
            self.block_size
        )

        idx = torch.randint(
            0, self.vocab_size,
            (self.batch_size, self.sequence_length)
        )

        output = layer(idx)

        self.assertEqual(
            output.shape,
            (self.batch_size, self.sequence_length, self.embedding_dim)
        )

    def test_embedding_output_is_finite(self):
        layer = Embedding(
            self.vocab_size,
            self.embedding_dim,
            self.block_size
        )

        idx = torch.randint(
            0, self.vocab_size,
            (self.batch_size, self.sequence_length)
        )

        output = layer(idx)

        self.assertTrue(torch.isfinite(output).all())

    def test_multihead_attention_output_shape(self):
        layer = MultiHeadAttention(
            self.embedding_dim,
            self.block_size,
            self.num_heads
        )

        output = layer(self.x)

        self.assertEqual(output.shape, self.x.shape)

    def test_multihead_attention_head_count(self):
        layer = MultiHeadAttention(
            self.embedding_dim,
            self.block_size,
            self.num_heads
        )

        self.assertEqual(len(layer.heads), self.num_heads)

    def test_multihead_attention_projection(self):
        layer = MultiHeadAttention(
            self.embedding_dim,
            self.block_size,
            self.num_heads
        )

        self.assertEqual(
            layer.projection.in_features,
            self.embedding_dim
        )

        self.assertEqual(
            layer.projection.out_features,
            self.embedding_dim
        )

    def test_multihead_attention_output_is_finite(self):
        layer = MultiHeadAttention(
            self.embedding_dim,
            self.block_size,
            self.num_heads
        )

        output = layer(self.x)

        self.assertTrue(torch.isfinite(output).all())

    def test_feedforward_output_shape(self):
        layer = FeedForward(
            self.embedding_dim,
            self.hidden_dim
        )

        output = layer(self.x)

        self.assertEqual(output.shape, self.x.shape)

    def test_transformer_block_output_shape(self):
        layer = TransformerBlock(
            self.embedding_dim,
            self.block_size,
            self.num_heads,
            self.hidden_dim
        )

        output = layer(self.x)

        self.assertEqual(output.shape, self.x.shape)

    def test_transformer_block_output_is_finite(self):
        layer = TransformerBlock(
            self.embedding_dim,
            self.block_size,
            self.num_heads,
            self.hidden_dim
        )

        output = layer(self.x)

        self.assertTrue(torch.isfinite(output).all())

    def test_gpt_output_shape(self):
        model = GPTLanguageModel(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            block_size=self.block_size,
            num_heads=self.num_heads,
            hidden_dim=self.hidden_dim,
            num_layers=2
        )

        idx = torch.randint(
            0,
            self.vocab_size,
            (self.batch_size, self.sequence_length)
        )

        logits = model(idx)

        self.assertEqual(
            logits.shape,
            (self.batch_size, self.sequence_length, self.vocab_size)
        )

    def test_gpt_output_is_finite(self):
        model = GPTLanguageModel(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            block_size=self.block_size,
            num_heads=self.num_heads,
            hidden_dim=self.hidden_dim,
            num_layers=2
        )

        idx = torch.randint(
            0,
            self.vocab_size,
            (self.batch_size, self.sequence_length)
        )

        logits = model(idx)

        self.assertTrue(torch.isfinite(logits).all())

    def test_gpt_backward_pass(self):
        model = GPTLanguageModel(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            block_size=self.block_size,
            num_heads=self.num_heads,
            hidden_dim=self.hidden_dim,
            num_layers=2
        )

        idx = torch.randint(
            0,
            self.vocab_size,
            (self.batch_size, self.sequence_length)
        )

        logits = model(idx)
        loss = logits.mean()
        loss.backward()

        self.assertIsNotNone(
            model.embedding.token_embedding.weight.grad
        )


if __name__ == "__main__":
    unittest.main()
