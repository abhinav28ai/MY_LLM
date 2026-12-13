
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .tokenizer import CharTokenizer
from .dataset import NextTokenDataset
from .model.gpt_model import GPTLanguageModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "input.txt"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"




CONFIG = {
    "batch_size": 32,
    "block_size": 128,
    "embedding_dim": 64,
    "num_heads": 8,
    "hidden_dim": 256,
    "num_layers": 4,
    "learning_rate": 0.001,
    "max_iters": 5000,
    "eval_interval": 200,
    "eval_iters": 50
}




def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def calculate_loss(logits, targets):
    batch_size, sequence_length, vocab_size = logits.shape

    logits = logits.reshape(batch_size * sequence_length, vocab_size)
    targets = targets.reshape(batch_size * sequence_length)

    criterion = nn.CrossEntropyLoss()

    return criterion(logits, targets)


@torch.no_grad()
def estimate_loss(model, train_loader, val_loader, device):
    model.eval()

    results = {}

    for name, loader in [
        ("train", train_loader),
        ("val", val_loader)
    ]:
        losses = []
        data_iterator = iter(loader)

        for _ in range(CONFIG["eval_iters"]):
            try:
                x, y = next(data_iterator)
            except StopIteration:
                data_iterator = iter(loader)
                x, y = next(data_iterator)

            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = calculate_loss(logits, y)

            losses.append(loss.item())

        results[name] = sum(losses) / len(losses)

    model.train()

    return results


def main():
    torch.manual_seed(42)

    device = get_device()

    print("Using device:", device)

    text = DATASET_PATH.read_text(encoding="utf-8")

    tokenizer = CharTokenizer(text)
    token_ids = tokenizer.encode(text)

    vocab_size = tokenizer.vocab_size

    split_index = int(0.9 * len(token_ids))

    train_ids = token_ids[:split_index]
    val_ids = token_ids[split_index:]

    train_dataset = NextTokenDataset(
        train_ids,
        CONFIG["block_size"]
    )

    val_dataset = NextTokenDataset(
        val_ids,
        CONFIG["block_size"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        drop_last=True
    )

    print("Vocabulary size:", vocab_size)
    print("Training tokens:", len(train_ids))
    print("Validation tokens:", len(val_ids))

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=CONFIG["embedding_dim"],
        block_size=CONFIG["block_size"],
        num_heads=CONFIG["num_heads"],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"]
    )

    model.train()

    train_iterator = iter(train_loader)

    for step in range(CONFIG["max_iters"]):

        try:
            x, y = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            x, y = next(train_iterator)

        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        loss = calculate_loss(logits, y)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        optimizer.step()

        if step % CONFIG["eval_interval"] == 0:
            losses = estimate_loss(
                model,
                train_loader,
                val_loader,
                device
            )

            print(
                f"Step {step}: "
                f"Train Loss: {losses['train']:.4f}, "
                f"Validation Loss: {losses['val']:.4f}"
            )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": {
            **CONFIG,
            "vocab_size": vocab_size
        },
        "stoi": tokenizer.stoi,
        "itos": tokenizer.itos
    }

    torch.save(
    checkpoint,
    CHECKPOINT_DIR / "experiment5_checkpoint.pth"
    )

    print("\nTraining completed!")
    print("Checkpoint saved successfully.")


if __name__ == "__main__":
    main()
