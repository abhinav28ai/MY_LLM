
# MY_LLM

### Build. Train. Understand.

MY_LLM is an educational implementation of a small decoder-only language model built from scratch using Python and PyTorch.

The project explores how a GPT-style language model works internally — from character-level tokenization and embeddings to self-attention, Transformer blocks, training, and text generation.

Rather than relying on a pre-trained language model, this project builds the core architecture step by step to make the underlying concepts easier to understand, experiment with, and reproduce.

## Project Goals

- Understand the fundamental components of a GPT-style language model.
- Implement character-level tokenization and next-token prediction.
- Build a decoder-only Transformer architecture using PyTorch.
- Understand self-attention, causal masking, and multi-head attention.
- Train and evaluate a language model on a real text dataset.
- Experiment with model configurations and compare their performance.
- Document implementation decisions, experiments, observations, and limitations.

## Features

- Character-level tokenizer with encoding and decoding.
- Next-token dataset preparation using input-target sequences.
- Token and positional embeddings.
- Scaled dot-product self-attention.
- Causal masking to prevent access to future tokens.
- Multi-head attention with output projection.
- Feed-forward neural network.
- Pre-LayerNorm Transformer blocks with residual connections.
- Decoder-only GPT language model.
- Training and validation using cross-entropy loss.
- AdamW optimization.
- Automatic device selection (Apple Silicon MPS, CUDA, or CPU).
- Checkpoint saving and model loading.
- Temperature-based text generation.
- Experiment tracking and model comparison.
- Automated tests using Python's unittest framework.

## Model Architecture

MY_LLM follows a decoder-only Transformer architecture.

`![MY_LLM Character-Level Transformer Architecture](assets/architecture.webp)`

```text
              Input Text
                  |
                  v
           Character Tokenizer
                  |
                  v
             Token IDs
                  |
                  v
          Token Embeddings
                  +
        Positional Embeddings
                  |
                  v
          Transformer Blocks
                  |
          +-------+-------+
          |               |
          v               |
      LayerNorm           |
          |               |
          v               |
    Multi-Head Attention  |
          |               |
          +---- Residual --+
                  |
                  v
              LayerNorm
                  |
                  v
            Feed Forward
                  |
                  +---- Residual
                  |
                  v
            Final LayerNorm
                  |
                  v
              LM Head
                  |
                  v
                Logits
                  |
                  v
          Next-Token Prediction
                  |
                  v
            Text Generation
```

### Core Components

| Component             | Purpose                                                                           |
| --------------------- | --------------------------------------------------------------------------------- |
| Character Tokenizer   | Converts characters into integer IDs and back.                                    |
| Token Embeddings      | Represents token IDs as learnable vectors.                                        |
| Positional Embeddings | Adds information about token positions.                                           |
| Self-Attention        | Learns relationships between tokens.                                              |
| Causal Masking        | Prevents the model from looking at future tokens.                                 |
| Multi-Head Attention  | Allows multiple attention heads to learn different relationships.                 |
| Feed-Forward Network  | Processes each token representation.                                              |
| Transformer Block     | Combines attention, feed-forward layers, normalization, and residual connections. |
| LM Head               | Converts hidden representations into vocabulary logits.                           |

## Project Structure

```text
MY_LLM/
│
├── data/
│   └── input.txt
│
├── src/
│   ├── __init__.py
│   ├── prepare_data.py
│   ├── tokenizer.py
│   ├── dataset.py
│   ├── train.py
│   ├── generate.py
│   │
│   └── model/
│       ├── __init__.py
│       ├── embeddings.py
│       ├── attention.py
│       ├── multi_head_attention.py
│       ├── feed_forward.py
│       ├── transformer_block.py
│       └── gpt_model.py
│
├── experiments/
│   ├── experiment_log.md
│   ├── generation_analysis.md
│   └── results.csv
│
├── tests/
│   ├── __init__.py
│   ├── test_tokenizer.py
│   ├── test_dataset.py
│   ├── test_attention.py
│   └── test_model.py
│
├── checkpoints/          # Local model checkpoints (not tracked by Git)
│
├── README.md
├── NOTES.md
├── requirements.txt
└── .gitignore
```

## Dataset

This project uses the **Tiny Shakespeare** dataset.

- Source: [Tiny Shakespeare – Andrej Karpathy](https://github.com/karpathy/char-rnn)
- Dataset file: `data/input.txt`
- Dataset size: approximately 1.1 million characters.
- Vocabulary size: 65 unique characters.

The dataset is divided chronologically into:

| Split      | Characters | Percentage |
| ---------- | ---------: | ---------: |
| Training   |  1,003,854 |        90% |
| Validation |    111,540 |        10% |

The chronological split is performed before creating training and validation sequences to prevent sequences from crossing the split boundary.

### Download the Dataset

If the dataset is not already present, run:

```bash
mkdir -p data

curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/input.txt
```

Inspect the dataset:

```bash
python -m src.prepare_data
```

## Installation and Setup

### Requirements

- Python 3.10 or later
- PyTorch
- NumPy
- Git

### 1. Clone the repository

```bash
git clone https://github.com/abhinav28ai/MY_LLM.git

cd MY_LLM
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify PyTorch

```bash
python -c "import torch; print(torch.__version__)"
```

The training script automatically selects an available device:

- Apple Silicon MPS
- CUDA
- CPU

## Training

Run the training script from the project root:

```bash
python -m src.train
```

The training pipeline includes:

1. Loading the text dataset.
2. Building the character vocabulary.
3. Encoding the text into token IDs.
4. Creating training and validation datasets.
5. Loading batches using DataLoader.
6. Forward propagation through the GPT model.
7. Calculating cross-entropy loss.
8. Backpropagation and parameter updates.
9. Periodic training and validation evaluation.
10. Saving model checkpoints.

The current training configuration is Experiment 5.

Model checkpoints are saved inside the local `checkpoints/` directory, which is excluded from Git.

## Text Generation

Generate text using trained model checkpoints:

```bash
python -m src.generate
```

The generation script compares:

- Baseline
- Experiment 2
- Experiment 4 (Best)
- Experiment 5

The current generation settings are:

| Setting            |      Value |
| ------------------ | ---------: |
| Prompt             | `ROMEO:` |
| Maximum new tokens |        300 |
| Temperature        |        0.8 |
| Random seed        |         42 |

The model generates one character at a time by predicting a probability distribution over the vocabulary and sampling the next character.

Temperature controls the randomness of the sampling process.

**Note:** The generation script expects the corresponding local checkpoint files to exist in `checkpoints/`. Checkpoints are not included in the Git repository.

## Experiments and Results

Five experiments were conducted after establishing the baseline configuration.

The experiments investigate the effects of learning rate, training iterations, model capacity, context length, Transformer depth, and attention heads.

### Experimental Results

| Model        | Embedding | Heads | Layers | Block Size | Train Loss | Validation Loss | Perplexity |
| ------------ | --------: | ----: | -----: | ---------: | ---------: | --------------: | ---------: |
| Baseline     |        32 |     4 |      2 |        128 |     2.4650 |          2.5392 |      12.67 |
| Experiment 1 |        32 |     4 |      2 |        128 |     2.1051 |          2.1869 |       8.91 |
| Experiment 2 |        64 |     4 |      2 |        128 |     1.7897 |          1.8658 |       6.46 |
| Experiment 3 |        64 |     4 |      2 |        256 |     1.8538 |          1.9586 |       7.09 |
| Experiment 4 |        64 |     4 |      4 |        128 |     1.5901 |          1.6499 |       5.21 |
| Experiment 5 |        64 |     8 |      4 |        128 |     1.6895 |          1.7662 |       5.85 |

### Best Configuration

**Experiment 4** achieved the lowest recorded validation loss.

| Parameter           |              Value |
| ------------------- | -----------------: |
| Learning rate       |              0.001 |
| Batch size          |                 32 |
| Block size          |                128 |
| Embedding dimension |                 64 |
| Attention heads     |                  4 |
| Hidden dimension    |                256 |
| Transformer layers  |                  4 |
| Validation loss     |             1.6499 |
| Perplexity          | Approximately 5.21 |

### Key Observations

- Increasing model capacity improved the results compared with the baseline.
- Increasing context length did not improve validation performance in Experiment 3.
- Increasing Transformer depth from two to four layers improved validation loss in Experiment 4.
- Increasing attention heads from four to eight did not improve performance in Experiment 5.
- Experiment 4 produced the best validation loss and the most convincing qualitative generation sample among the compared models.

The experiment records and generation observations are available in:

- `experiments/experiment_log.md`
- `experiments/generation_analysis.md`
- `experiments/results.csv`

**Experimental note:** Some experiments changed multiple parameters simultaneously. Therefore, their results should not be interpreted as isolating the effect of each individual parameter. The Experiment 2 vs. Experiment 4 and Experiment 4 vs. Experiment 5 comparisons provide more controlled comparisons.

Loss values are the last recorded evaluation values, not necessarily measurements at the final training iteration.

## Automated Testing

The project includes automated tests using Python's built-in `unittest` framework.

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

### Test Coverage

| Test Module      |        Tests |
| ---------------- | -----------: |
| Tokenizer        |            5 |
| Dataset          |            5 |
| Attention        |            4 |
| Model Components |           12 |
| **Total**  | **26** |

The tests verify vocabulary construction, encoding and decoding, sequence preparation, tensor shapes, causal masking, model components, finite outputs, and gradient propagation.

**Current result: 26 tests passed.**

## Limitations

MY_LLM is a small educational language model, not a production-scale LLM.

Current limitations include:

- Character-level tokenization rather than subword tokenization.
- A relatively small training dataset.
- Limited model parameters and training compute.
- Text generation restricted to patterns learned from Tiny Shakespeare.
- No guarantee of grammatical correctness or factual accuracy.
- Experimental results may vary across hardware and software environments.

The model learns statistical patterns in its training data. Its generated text should not be interpreted as evidence of human-like language understanding.

## Learning Outcomes

Through this project, the implementation explores:

- How text is represented numerically.
- How token and positional embeddings work.
- How attention calculates relationships between tokens.
- Why causal masking is necessary in autoregressive language models.
- How Transformer blocks combine attention and feed-forward networks.
- How neural networks learn through backpropagation.
- How training and validation losses measure model performance.
- How model configurations influence generation quality.

## Future Improvements

Possible extensions include:

- More systematic hyperparameter experiments.
- Training and validation loss visualizations.
- Improved evaluation of generated text.
- Additional generation controls.
- More efficient training and inference.

## Acknowledgements

- [Andrej Karpathy](https://github.com/karpathy) for the Tiny Shakespeare dataset and educational resources.
- [PyTorch](https://pytorch.org/) for the deep learning framework.

---

**MY_LLM — Build. Train. Understand.**

An open-source learning project exploring language models from the ground up.
