import torch
import torch.nn as nn

class Embedding(nn.Module):
    def __init__(self,vocab_size,embedding_dim,block_size):
        super().__init__()
        self.token_embedding=nn.Embedding(vocab_size,embedding_dim)
        self.position_embedding = nn.Embedding(block_size,embedding_dim)
    def forward(self,idx):
        batch_size,sequence_len=idx.shape
        token_emb = self.token_embedding(idx)
        positions=torch.arange(sequence_len,device=idx.device)
        position_emb = self.position_embedding(positions)
        x=token_emb + position_emb
        return x
if __name__ == "__main__":


    vocab_size = 65
    embedding_dim = 32
    block_size = 8
    batch_size = 4
    idx = torch.randint(
        0,
        vocab_size,
        (batch_size, block_size)
    )
    embedding_layer = Embedding(
        vocab_size,
        embedding_dim,
        block_size
    )
    output = embedding_layer(idx)

    print("Input shape:", idx.shape)
    print("Output shape:", output.shape)

    print("\nFirst token embedding:")
    print(output[0, 0])

    print("\nPASSED")