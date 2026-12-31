"""Compare four tokenizers on the same text. Run beside Tokenizer.py."""

import csv
from pathlib import Path

import tiktoken

from config import get_tokenizer_path
from Tokenizer import load_tokenizer, encode, decode


# The first two inputs differ by exactly one space.
CASES = [
    ("single_space", "I want a hat."),
    ("repeated_spaces", "I want  a hat."),
    ("compound", "toothbrush"),
    ("misspelling", "tomorow"),
    ("number", "12345"),
    ("date", "2026-12-31"),
    ("punctuation", "Wait... really?!"),
    ("indentation", "    return x"),
]


def record(rows, case, text, method, pieces, restored, unknowns=0):
    """Use the same word count for all methods, before any formatting is lost."""
    count = len(pieces)
    words = len(text.split())
    per_word = round(count / words, 3) if words else ""
    unk_pct = round(100 * unknowns / count, 2) if count else ""

    # repr keeps leading spaces visible and prevents dates being read as numbers.
    rows.append([case, repr(text), method, repr(pieces), count, words, per_word,
                 unknowns, unk_pct, repr(restored), restored == text])


def main():
    vocab, merges = load_tokenizer(get_tokenizer_path(1500))
    reference = tiktoken.get_encoding("cl100k_base")
    rows = []

    for case, text in CASES:
        chars = list(text)
        record(rows, case, text, "Character", chars, "".join(chars))

        # split() discards the original separators. Rebuild with one space.
        words = text.split()
        record(rows, case, text, "Whitespace", words, " ".join(words))

        # Use the saved model without adding BOS, EOS or padding.
        ids = encode(text, vocab, merges)
        restored = decode(vocab, merges, ids)
        if isinstance(restored, tuple):
            restored, reverse_vocab = restored
            pieces = [reverse_vocab[token_id] for token_id in ids]
        else:
            # Short examples only. Decode each ID to show its individual piece.
            pieces = [decode(vocab, merges, [token_id]) for token_id in ids]
        record(rows, case, text, "BPE 1500", pieces, restored, ids.count(vocab["<UNK>"]))

        # Each example is ASCII, so individual tokens also decode cleanly.
        ids = reference.encode(text)
        pieces = [reference.decode([token_id]) for token_id in ids]
        record(rows, case, text, "Tiktoken cl100k_base", pieces, reference.decode(ids))

    output = Path(__file__).parent / "results" / "experiment_2.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "input_repr", "tokenizer", "pieces", "tokens",
                         "words", "tokens_per_word", "unk_count", "unk_pct",
                         "decoded_repr", "exact_round_trip"])
        writer.writerows(rows)

    print(f"Saved {len(rows)} comparisons to {output}")


if __name__ == "__main__":
    main()
