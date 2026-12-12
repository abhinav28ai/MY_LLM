from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "input.txt"
class CharTokenizer:
    def __init__(self,text):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        #ch to int
        self.stoi={ch: idx for idx, ch in enumerate(self.chars)}
        #int to ch
        self.itos={idx: ch for idx, ch in enumerate(self.chars)}
    def encode(self,text):
        return [self.stoi[ch] for ch in text]#ch = character
    def decode(self,ids):#ids = id number
        return "".join(self.itos[idx] for idx in ids)#idx=index
def main():
    text = DATASET_PATH.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    sample_txt = "Hello Shakespeare!"
    encoded = tokenizer.encode(sample_txt)
    decoded = tokenizer.decode(encoded)
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Sample text:", sample_txt)
    print("Encoded IDs:", encoded)
    print("Decoded text:", decoded)

    assert decoded == sample_txt
    print("\nPASSED")
if __name__=="__main__":
    main()