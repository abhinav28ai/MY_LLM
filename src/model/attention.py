import torch
import torch.nn as nn
import math

class Attention(nn.Module):
    def __init__(self,embedding_dim, block_size):
        super().__init__()
        self.q = nn.Linear(embedding_dim,embedding_dim)#Query
        self.k = nn.Linear(embedding_dim,embedding_dim)#Key
        self.v = nn.Linear(embedding_dim,embedding_dim)#Value
        mask = torch.tril(torch.ones(block_size,block_size))
        self.register_buffer("mask",mask)
    def forward(self,x):
        batch_size,sequence_len,embedding_dim=x.shape
        Q=self.q(x)
        K=self.k(x)
        V=self.v(x)
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(embedding_dim)
        scores = scores.masked_fill(self.mask[:sequence_len, :sequence_len] == 0,float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        output = weights @ V
        return output
if __name__ == "__main__":

    embedding_dim = 32
    block_size = 8
    batch_size = 4

    x = torch.randn(batch_size, block_size, embedding_dim)

    attention = Attention(embedding_dim, block_size)

    output = attention(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    with torch.no_grad():
        Q = attention.q(x)
        K = attention.k(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(embedding_dim)

        scores = scores.masked_fill(
            attention.mask[:block_size, :block_size] == 0,
            float("-inf")
        )

        weights = torch.softmax(scores, dim=-1)

        print("\nAttention weights for first example:")
        print(weights[0])

        print("\nFuture attention weights:")
        print(weights[0].triu(diagonal=1))

        assert torch.all(weights.triu(diagonal=1) == 0)

        print("\nCausal mask test PASSED")

    print("\nPASSED")