
# MY_LLM — Experiment Log

## 1. Objective

The objective of these experiments is to understand how different model configurations affect the performance of a small decoder-only Transformer language model.

The experiments use the Tiny Shakespeare dataset and evaluate performance using training loss, validation loss, and perplexity.

## 2. Baseline Configuration

- Learning Rate: 0.0003
- Training Iterations: 3000
- Batch Size: 32
- Block Size: 128
- Embedding Dimension: 32
- Attention Heads: 4
- Hidden Dimension: 128
- Transformer Layers: 2

Baseline Validation Loss: 2.5392

## 3. Experiments

### Experiment 1 — Learning Rate and Training Iterations

Changes:

- Learning rate increased from 0.0003 to 0.001.
- Training iterations increased from 3000 to 5000.

Validation Loss: 2.1869

Observation:
The model achieved lower validation loss than the baseline. Since both learning rate and training duration changed, their individual effects cannot be isolated.

### Experiment 2 — Model Capacity

Changes:

- Embedding dimension increased from 32 to 64.
- Hidden dimension increased from 128 to 256.

Validation Loss: 1.8658

Observation:
Increasing model capacity improved validation performance compared with Experiment 1.

### Experiment 3 — Context Length

Change:

- Block size increased from 128 to 256.

Validation Loss: 1.9586

Observation:
The longer context did not improve validation performance under this configuration. Experiment 2 performed better.

### Experiment 4 — Transformer Depth

Change:

- Transformer layers increased from 2 to 4.

Validation Loss: 1.6499

Observation:
This experiment achieved the best validation result. Increasing Transformer depth improved performance compared with Experiment 2.

### Experiment 5 — Number of Attention Heads

Change:

- Attention heads increased from 4 to 8.

Validation Loss: 1.7662

Observation:
Increasing the number of attention heads did not improve validation performance. Experiment 4 remained better.

## 4. Overall Results

| Model        | Validation Loss | Perplexity |
| ------------ | --------------: | ---------: |
| Baseline     |          2.5392 |      12.67 |
| Experiment 1 |          2.1869 |       8.91 |
| Experiment 2 |          1.8658 |       6.46 |
| Experiment 3 |          1.9586 |       7.09 |
| Experiment 4 |          1.6499 |       5.21 |
| Experiment 5 |          1.7662 |       5.85 |

## 5. Best Configuration

Experiment 4 achieved the lowest validation loss.

- Learning Rate: 0.001
- Batch Size: 32
- Block Size: 128
- Embedding Dimension: 64
- Attention Heads: 4
- Hidden Dimension: 256
- Transformer Layers: 4

Best Validation Loss: 1.6499

Best Perplexity: Approximately 5.21

## 6. Key Learnings

1. Increasing model capacity can improve language modelling performance.
2. A longer context window does not always improve results.
3. Increasing Transformer depth improved performance in these experiments.
4. Increasing attention heads did not automatically improve performance.
5. Model configuration and training settings must be evaluated together.

## 7. Limitations

- The model is a small educational character-level language model.
- Experiments were conducted using a single dataset.
- Some experiments changed multiple parameters simultaneously.
- Results may vary with different random seeds.
- Perplexity and loss do not fully measure the quality of generated text.

## 8. Conclusion

These experiments demonstrate how architectural and training configuration changes affect a small decoder-only Transformer language model.

Experiment 4 achieved the best validation performance among the tested configurations.

The project emphasizes learning through implementation, experimentation, evaluation, and transparent documentation.
