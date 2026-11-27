# cot-baseline

The gain from chain-of-thought prompting is measured against a direct answer. Many language models reason in writing even when asked for the final answer alone, so a direct answer obtained by asking can already contain part of the reasoning it is meant to exclude. Models differ in how often they do this, and the difference can change which models appear to gain most.

This package does two things:

- **It counts w**, the share of a model's requested answers that run past the length a forced answer allows. A requested answer is the reply to a request for the final answer alone. A forced answer is one whose opening the evaluator writes into the reply and then stops after a fixed number of tokens.
- **It corrects forced-baseline gains.** A gain measured against forced answers, multiplied by 1 − w, estimates the gain against requested answers. It needs no answer key and no judge model.

It holds no data and has no required dependencies.

## Install

```
pip install cot-baseline          # core
pip install "cot-baseline[hf]"    # also loads Hugging Face tokenizers by name
```

## Protocol

1. Ask each model for the final answer alone on a pilot set of questions, about 50 per model, and keep the whole reply.
2. Count each reply's tokens with that model's own tokenizer, leaving out special tokens. Different tokenizers give different counts, so counting words or using one tokenizer for every model changes w.
3. Set the cutoff to the number of tokens your forced baseline allows: 16 for short answers such as numbers or option letters, more where answers are long names. A reply is long when it runs past the cutoff.
4. w is the share of long replies. Multiply each model's forced-baseline gain by 1 − w.

The correction applies only to gains measured against a forced baseline. Do not apply it to gains measured against requested answers, which already contain the spontaneous reasoning.

## Use

From Python:

```python
from cot_baseline import count_tokens, load_tokenizer, long_share, corrected_gain

lengths = count_tokens(replies, load_tokenizer("Qwen/Qwen3-8B"))
w = long_share(lengths, cutoff=16)
print(w, corrected_gain(forced_gain=24.0, w=w))
```

`count_tokens` also takes any function that returns a token list or a count. `correct_panel` ranks a whole panel, and `share_reordered` gives the share of model pairs that two sets of gains put in opposite order.

From the command line:

```
cot-baseline w examples/lengths.csv                      # columns: model, n_tokens
cot-baseline w replies.csv --tokenizer Qwen/Qwen3-8B     # columns: model, answer
cot-baseline w replies.csv --tokenizer-column tokenizer  # one tokenizer per model, named in a column
cot-baseline correct examples/gains.csv                  # columns: model, forced_gain, w
```

Both commands write CSV to standard output.

## Tests

```
pip install -e ".[test]"
pytest
```

## Citation

If you use this package, please cite the paper "Spontaneous reasoning reorders language models’ gains from chain-of-thought" by Ariel, Hadad, Navon, Hamuel, Balicer and Cohen, and this software (see `CITATION.cff`). The code of the full study is at https://github.com/deanariel-md/spontaneous-reasoning.

## Licence

MIT.
