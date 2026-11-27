"""Command line: `cot-baseline w` and `cot-baseline correct`."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

from . import __version__
from .core import DEFAULT_CUTOFF, correct_panel, long_share
from .tokens import count_tokens, load_tokenizer


def _read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write(rows, fields, out):
    w = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


def cmd_w(a, out):
    rows = _read(a.answers)
    by_model = defaultdict(list)
    if rows and "n_tokens" in rows[0]:
        for r in rows:
            by_model[r["model"]].append(int(r["n_tokens"]))
    else:
        if not a.tokenizer and not a.tokenizer_column:
            sys.exit("answers without an n_tokens column need --tokenizer or --tokenizer-column")
        texts = defaultdict(list)
        for r in rows:
            texts[r["model"]].append(r["answer"])
        for model, ts in texts.items():
            name = a.tokenizer or next(r[a.tokenizer_column] for r in rows if r["model"] == model)
            by_model[model] = count_tokens(ts, load_tokenizer(name))
    res = [{"model": m, "n_answers": len(v), "w": f"{long_share(v, a.cutoff):.4f}"} for m, v in by_model.items()]
    _write(res, ["model", "n_answers", "w"], out)


def cmd_correct(a, out):
    res = correct_panel(_read(a.gains))
    for r in res:
        r["corrected_gain"] = f"{r['corrected_gain']:.4f}"
    fields = list(res[0].keys()) if res else ["model", "forced_gain", "w", "corrected_gain", "rank"]
    _write(sorted(res, key=lambda r: r["rank"]), fields, out)


def main(argv=None, out=None):
    out = out or sys.stdout
    p = argparse.ArgumentParser(prog="cot-baseline", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pw = sub.add_parser("w", help="share of long requested answers per model")
    pw.add_argument("answers", help="CSV with model and n_tokens, or model and answer")
    pw.add_argument("--cutoff", type=int, default=DEFAULT_CUTOFF, help="tokens the forced baseline allows (default 16)")
    pw.add_argument("--tokenizer", help="Hugging Face tokenizer name used for every model")
    pw.add_argument("--tokenizer-column", help="CSV column naming each model's tokenizer")
    pc = sub.add_parser("correct", help="corrected gains and ranks from forced-baseline gains")
    pc.add_argument("gains", help="CSV with model, forced_gain and w")
    a = p.parse_args(argv)
    {"w": cmd_w, "correct": cmd_correct}[a.cmd](a, out)


if __name__ == "__main__":  # pragma: no cover
    main()
