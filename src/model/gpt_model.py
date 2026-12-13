import torch
import torch.nn as nn

from .embeddings import Embedding
from .transformer_block import TransformerBlock
class GPTLanguageModel(nn.Module):
    def __init__(self,vocab_size,embedding_dim,block_size,num_heads,hidden_dim,num_layers):
        super().__init__()
        self.embedding = Embedding(vocab_size,embedding_dim,block_size)
        self.blocks=nn.Sequential(*[TransformerBlock(embedding_dim,block_size,num_heads,hidden_dim)
            for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)
    def forward(self, idx):
        x = self.embedding(idx)

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits
if __name__ == "__main__":
    vocab_size = 65
    embedding_dim = 32
    block_size = 8
    num_heads = 4
    hidden_dim = 128
    num_layers = 2

    batch_size = 4

    idx = torch.randint(
        0,
        vocab_size,
        (batch_size, block_size)
    )

    model = GPTLanguageModel(
        vocab_size,
        embedding_dim,
        block_size,
        num_heads,
        hidden_dim,
        num_layers
    )

    logits = model(idx)

    print("Input shape:", idx.shape)
    print("Logits shape:", logits.shape)

    assert logits.shape == (batch_size, block_size, vocab_size)

    print("\nGPT Language Model test PASSED")