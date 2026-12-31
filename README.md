
# AnimalGPT — GPT From Scratch

AnimalGPT is a domain-specific generative language model
designed to learn animal-related information using a
decoder-only Transformer architecture implemented from
scratch in PyTorch.

## Project Objectives

- Develop a GPT-style language model without pretrained weights.
- Build a custom animal-domain dataset.
- Implement byte-level BPE tokenization.
- Implement causal multi-head self-attention.
- Explore pretraining and supervised fine-tuning.
- Evaluate language modelling and question-answering performance.

## Architecture

- Token and Positional Embeddings
- Scaled Dot-Product Attention
- Causal Multi-Head Self-Attention
- Feed-Forward Neural Networks
- Residual Connections
- Layer Normalization
- GELU Activation
- Decoder-Only Transformer Blocks

## Dataset

A custom starter dataset containing 94 animal profiles,
including information about classification, habitats,
diet and behaviour.

Optional Wikipedia article collection supports corpus expansion.

## Technologies

Python, PyTorch, NLP, BPE Tokenization,
Transformer, CUDA, Matplotlib and Gradio.

## How to Run

1. Open AnimalGPT_Complete.ipynb in Google Colab.
2. Enable GPU acceleration.
3. Run the notebook cells in order.

## Evaluation

- Cross-Entropy Loss
- Perplexity
- Next-Token Accuracy
- Bigram Baseline Comparison
- Question-Answering Evaluation

Training results will be added after experiments are completed.

## Limitations

AnimalGPT is an educational language model.
Its generated information may be inaccurate.

## References

- Attention Is All You Need (2017)
- Andrej Karpathy — Let's build GPT: from scratch

## Author

Bhavna Bhavna
