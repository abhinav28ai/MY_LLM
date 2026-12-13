import torch
import torch.nn as nn

from .multi_head_attention import MultiHeadAttention
from .feed_forward import FeedForward
class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, block_size, num_heads, hidden_dim):
        super().__init__()

        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadAttention(
            embedding_dim, block_size, num_heads
        )

        self.feed_forward = FeedForward(
            embedding_dim, hidden_dim
        )
    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x
if __name__ == "__main__":
    embedding_dim = 32
    block_size = 8
    num_heads = 4
    hidden_dim = 128
    batch_size = 4

    x = torch.randn(batch_size, block_size, embedding_dim)

    transformer = TransformerBlock(
        embedding_dim, block_size, num_heads, hidden_dim
    )

    output = transformer(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    assert output.shape == x.shape

    print("\nTransformer Block test PASSED")