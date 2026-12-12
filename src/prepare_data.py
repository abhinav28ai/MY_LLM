from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent#To find project root directory
DATASET_PATH = PROJECT_ROOT/"data"/"input.txt"
def inspect_dataset():
    text = DATASET_PATH.read_text(encoding="utf-8")
    split_index = int(0.9*len(text))#dividing data original text in 2 90% to tain and 10% to validate
    train_text = text[:split_index]
    val_text=text[split_index:]
    print("Training ch:", len(train_text))
    print("Validation ch:", len(val_text))
    total_ch = len(text)
    total_lines=len(text.splitlines())
    unique_ch = set(text)
    print("===== DATASET INFORMATION =====")
    print(DATASET_PATH)
    print("Total characters:", total_ch)
    print("Total lines:", total_lines)
    print("Unique characters:", len(unique_ch))
    print(repr(sorted(unique_ch)))#makes invisible or special characters easier to identify.

    print(text[:500])
    ch_counts = Counter(text)
    print("Top 10 Most common characters")
    for character,count in ch_counts.most_common(10):
        print(repr(character),":",count)
if __name__ == "__main__":
    inspect_dataset()