import torch 
import torch.nn as nn
class FeedForward(nn.Module):
    def __init__(self,embedding_dim,hidden_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, x):

        return self.network(x)
if __name__ == "__main__":
    embedding_dim = 32
    hidden_dim = 128

    batch_size = 4
    sequence_length = 8

    x = torch.randn(batch_size, sequence_length, embedding_dim)

    feed_forward = FeedForward(embedding_dim, hidden_dim)

    output = feed_forward(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    assert output.shape == x.shape

    print("\nFeedForward test PASSED")