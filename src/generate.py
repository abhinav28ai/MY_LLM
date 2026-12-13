
from pathlib import Path

import torch

from .model.gpt_model import GPTLanguageModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASELINE_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "baseline_checkpoint.pth"
EXPERIMENT2_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "experiment2_checkpoint.pth"
EXPERIMENT4_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "experiment4_checkpoint.pth"
EXPERIMENT5_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "experiment5_checkpoint.pth"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    config = checkpoint["model_config"]

    model = GPTLanguageModel(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        block_size=config["block_size"],
        num_heads=config["num_heads"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]

    return model, stoi, itos, config


@torch.no_grad()
def generate(
    model,
    idx,
    max_new_tokens,
    block_size,
    temperature=1.0
):
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]

        logits = model(idx_cond)
        logits = logits[:, -1, :]

        logits = logits / temperature

        probabilities = torch.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        idx = torch.cat((idx, next_token), dim=1)

    return idx


def generate_text(
    model,
    prompt,
    stoi,
    itos,
    config,
    device,
    max_new_tokens,
    temperature
):
    encoded_prompt = [stoi[ch] for ch in prompt]

    input_ids = torch.tensor(
        [encoded_prompt],
        dtype=torch.long,
        device=device
    )

    generated_ids = generate(
        model=model,
        idx=input_ids,
        max_new_tokens=max_new_tokens,
        block_size=config["block_size"],
        temperature=temperature
    )

    generated_text = "".join(
        itos[token_id]
        for token_id in generated_ids[0].tolist()
    )

    return generated_text


def main():
    device = get_device()

    print("Using device:", device)

    prompt = "ROMEO:"
    max_new_tokens = 300
    temperature = 0.8

    checkpoints = {
    "Baseline": BASELINE_CHECKPOINT,
    "Experiment 2": EXPERIMENT2_CHECKPOINT,
    "Experiment 4 (Best)": EXPERIMENT4_CHECKPOINT,
    "Experiment 5": EXPERIMENT5_CHECKPOINT
}

    for name, checkpoint_path in checkpoints.items():

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        model, stoi, itos, config = load_model(
            checkpoint_path,
            device
        )

        torch.manual_seed(42)

        generated_text = generate_text(
            model=model,
            prompt=prompt,
            stoi=stoi,
            itos=itos,
            config=config,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

        print(f"\n{'=' * 20} {name} {'=' * 20}")
        print(generated_text)


if __name__ == "__main__":
    main()
