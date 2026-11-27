"""Token counts with the evaluated model's own tokenizer."""
from __future__ import annotations

from typing import Callable, Iterable, Union

Tokenizer = Union[Callable[[str], object], object]


def count_tokens(texts: Iterable[str], tokenizer: Tokenizer) -> list[int]:
    """Number of tokens in each text.

    `tokenizer` can be a Hugging Face tokenizer (anything with `encode`), or a function that returns
    either a token list or a count. Special tokens are not counted.
    """
    out = []
    for t in texts:
        if hasattr(tokenizer, "encode"):
            try:
                ids = tokenizer.encode(t, add_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(t)
        else:
            ids = tokenizer(t)
        out.append(ids if isinstance(ids, int) else len(ids))
    return out


def load_tokenizer(name: str):
    """A Hugging Face tokenizer by model name. Needs the optional `transformers` dependency."""
    try:
        from transformers import AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError("install with `pip install cot-baseline[hf]` to load tokenizers by name") from e
    return AutoTokenizer.from_pretrained(name)
