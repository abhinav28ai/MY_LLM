import torch
import torch.nn as nn

from .attention import Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, block_size, num_heads):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            Attention(self.head_dim, block_size)
            for _ in range(num_heads)
        ])
        self.projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        batch_size, sequence_length, embedding_dim = x.shape
        x = x.view(batch_size, sequence_length, self.num_heads, self.head_dim)
        x=x.transpose(1,2)
        head_outputs = [head(x[:, i, :, :]) for i, head in enumerate(self.heads)]
        output = torch.cat(head_outputs, dim=-1)
        output = self.projection(output)
        return output
if __name__ == "__main__":
    embedding_dim = 32
    block_size = 8
    batch_size = 4
    num_heads = 4

    x = torch.randn(batch_size, block_size, embedding_dim)

    attention = MultiHeadAttention(embedding_dim, block_size, num_heads)

    output = attention(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    assert output.shape == x.shape

    print("\nMulti-Head Attention test PASSED")