
# MY_LLM — Generation Analysis

## Objective

To compare the text-generation behaviour of different MY_LLM checkpoints using identical generation settings.

## Experimental Settings

- Prompt: ROMEO:
- Maximum new tokens: 300
- Temperature: 0.8
- Random seed: 42
- Dataset: Tiny Shakespeare

## Models Compared

1. Baseline
2. Experiment 2
3. Experiment 4
4. Experiment 5

## Observations

### Baseline

Generated text contains mostly random-looking character combinations. Word formation and dialogue structure are weak.

### Experiment 2

Generated text contains more recognizable words, character names, and dialogue-like patterns.

### Experiment 4

Generated text shows improved sentence-like structure, recognizable Shakespeare-style dialogue patterns, and better word formation among the compared models.

### Experiment 5

Generated text contains recognizable words and dialogue patterns, but did not show a clear improvement over Experiment 4.

## Conclusion

Experiment 4 showed the strongest overall qualitative result in this comparison.

The results suggest that improving model capacity and Transformer depth helped the model learn more useful character-level patterns.

However, generated text remains imperfect and does not demonstrate human-level language understanding.

These observations are qualitative and are based on the generated samples, not a formal human evaluation.
