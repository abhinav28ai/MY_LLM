
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from .tokenizer import CharTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "input.txt"


class NextTokenDataset(Dataset):

    def __init__(self, token_ids, block_size):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, index):
        x = self.data[index:index + self.block_size]
        y = self.data[index + 1:index + self.block_size + 1]

        return x, y


def main():
    text = DATASET_PATH.read_text(encoding="utf-8")

    tokenizer = CharTokenizer(text)
    token_ids = tokenizer.encode(text)

    block_size = 8
    batch_size = 4

    split_index = int(0.9 * len(token_ids))

    train_ids = token_ids[:split_index]
    val_ids = token_ids[split_index:]

    train_dataset = NextTokenDataset(train_ids, block_size)
    val_dataset = NextTokenDataset(val_ids, block_size)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print("Vocabulary size:", tokenizer.vocab_size)
    print("Total tokens:", len(token_ids))

    print("\nTraining tokens:", len(train_ids))
    print("Validation tokens:", len(val_ids))

    print("\nTraining sequences:", len(train_dataset))
    print("Validation sequences:", len(val_dataset))

    x, y = next(iter(train_dataloader))

    print("\nTraining input shape:", x.shape)
    print("Training target shape:", y.shape)

    x, y = next(iter(val_dataloader))

    print("\nValidation input shape:", x.shape)
    print("Validation target shape:", y.shape)

    print("\nPASSED")


if __name__ == "__main__":
    main()
