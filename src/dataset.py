from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader
from tokenizer import CharTokenizer
PROJECT_ROOT=Path(__file__).resolve().parent.parent
DATASET_PATH=PROJECT_ROOT/ "data" / "input.txt"
class NextTokenDataset(Dataset):
    def __init__(self, tocken_ids, block_size):
        self.data=torch.tensor(tocken_ids,dtype=torch.long)
        self.block_size = block_size
    def __len__(self):
        return len(self.data)-self.block_size
    def __getitem__(self, index):#here we are writitng code for shifting x=1,2,3 then y=2,3,4 y to shift one place
        x = self.data[index:index+self.block_size]
        y = self.data[index+1:index+self.block_size+1]
        return x,y
def main():
    text = DATASET_PATH.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    token_ids = tokenizer.encode(text)
    block_size =8
    batch_size=4
    dataset = NextTokenDataset(token_ids, block_size)

    # Dataset se batches banana
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Total tokens:", len(token_ids))
    print("Total sequences:", len(dataset))

    # Ek batch inspect karna
    x, y = next(iter(dataloader))

    print("\nInput shape:", x.shape)
    print("Target shape:", y.shape)

    print("\nFirst input IDs:", x[0].tolist())
    print("First target IDs:", y[0].tolist())

    print("\nDecoded input:", tokenizer.decode(x[0].tolist()))
    print("Decoded target:", tokenizer.decode(y[0].tolist()))


if __name__ == "__main__":
    main()
    