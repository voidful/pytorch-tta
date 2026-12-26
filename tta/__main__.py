"""Check the T-TA architecture on CPU using synthetic IDs and random weights."""
import argparse
import re

import torch
from transformers import BertConfig

from .modeling_tta import TTALMModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentence", nargs="?", default="Hello, my dog is cute")
    args = parser.parse_args()
    words = re.findall(r"\w+|[^\w\s]", args.sentence)
    if not 1 <= len(words) <= 128:
        parser.error("Use a nonempty sample of at most 128 tokens.")
    # Reserve 0 for padding and 1 for the substitution check.
    vocab = {word: i + 2 for i, word in enumerate(dict.fromkeys(words))}
    ids = torch.tensor([[vocab[word] for word in words]])
    torch.manual_seed(42)
    model = TTALMModel(BertConfig(
        vocab_size=len(vocab) + 2, hidden_size=24, intermediate_size=48,
        num_attention_heads=3, num_hidden_layers=2, max_position_embeddings=128,
    )).eval()
    index = len(words) // 2
    changed = ids.clone()
    changed[0, index] = 1
    with torch.no_grad():
        result = model(ids, return_dict=True, output_hidden_states=True)
        alternative = model(changed, return_dict=True)
    delta = (result.logits[0, index] - alternative.logits[0, index]).abs().max().item()
    print("Untrained CPU example. Token IDs are local to this sentence.")
    print("Tokens:", words)
    print("Last hidden state:", tuple(result.hidden_states[-1].shape))
    print("Logits:", tuple(result.logits.shape))
    print(f"Replaced token {index} ({words[index]!r}). Max logit change at this position: {delta:g}")


if __name__ == "__main__":
    main()
