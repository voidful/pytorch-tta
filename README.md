# T-TA

A PyTorch implementation of ["Fast and Accurate Deep Bidirectional
Language Representations for Unsupervised Learning"](https://aclanthology.org/2020.acl-main.76/).

[Augmentation code](tta) · [Test cases](test_tta.py)

## Run a small example offline

This repository contains an implementation, **no trained T-TA checkpoint**.
From the checkout, install the dependencies in a virtual environment. The
example and tests run without downloading any model.

```sh
python -m pip install "torch>=2.6,<3" "transformers>=4.57,<6"
python -m tta
python -m tta "Hello, my cat is cute"
python -m unittest -v test_tta
```

The default sentence is `Hello, my dog is cute`. With a tiny random model,
six tokens and two reserved IDs the output includes

```text
Last hidden state: (1, 6, 24)
Logits: (1, 6, 8)
Replaced token 3 ('dog'). Max logit change at this position: 0
```

The example changes a single ID inside the same vocabulary and checks its
own position. A zero difference tests self-masking. It says nothing about
the quality of the predicted word. The toy vocabulary is local to one run.

## Introduction

**T-TA**, or **T**ransformer-based **T**ext **A**utoencoder,
is a new deep bidirectional language model for unsupervised learning tasks.
T-TA learns the straightforward learning objective, *language autoencoding*,
which is to predict all tokens in a sentence at once using only their context.
Unlike "masked language model", T-TA has *self-masking* mechanism
in order to avoid merely copying the input to output.
Unlike BERT (which is for fine-tuning the entire pre-trained model),
T-TA is especially beneficial to obtain contextual embeddings,
which are fixed representations of each input token
generated from the hidden layers of the trained language model.

T-TA model architecture is based on the [BERT](https://arxiv.org/abs/1810.04805) model architecture,
which is mostly a standard [Transformer](https://arxiv.org/abs/1706.03762) architecture.
This code is based on [huggingface's transformers](https://github.com/huggingface/transformers),
which includes methods for building customized vocabulary, preparing the Wikipedia dataset, etc.


## Use a BERT tokenizer and checkpoint

The first invocation needs Hub access or a local Transformers checkpoint.
A BERT checkpoint supplies compatible parameters. The shared key and value
projections and the language modeling head still need training. Missing
T-TA weights and an unused BERT pooler are expected when starting from BERT.

```python
import torch
from transformers import AutoTokenizer
from tta.modeling_tta import TTALMModel

source = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(source)
model = TTALMModel(source).eval()
inputs = tokenizer(["Hello, my dog is cute", "Hello!"], padding=True, return_tensors="pt")
with torch.no_grad():
    output = model(**inputs, return_dict=True, output_hidden_states=True)
print(output.hidden_states[-1].shape)  # [batch, tokens, hidden size]
print(output.logits.shape)            # [batch, tokens, vocabulary size]
```

For random initialization pass a `transformers.BertConfig` instead of a
checkpoint name. Use absolute positions. The default output is a tuple
with logits first, or loss followed by logits if you pass `labels`.
For training, set padding labels to `-100` and pass the tokenizer's
`attention_mask`. A batch with no supervised tokens returns zero loss.
The model uses shared projections across layers. Use `head_mask` to
disable attention heads without changing projection sizes.
