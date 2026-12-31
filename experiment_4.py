"""Experiment 4: test how the saved BPE tokenizer handles unfamiliar text."""

import csv
from pathlib import Path

from config import DATASETS_DIR, get_tokenizer_path
from Tokenizer import load_tokenizer, encode, decode


CASES = [
    ("control", "I want a hat."),
    ("word_1", "toothwant"),
    ("word_1_with_digit", "toothwant1"),
    ("word_2", "hatbrush"),
    ("word_2_with_emoji", "hatbrush🙂"),
    ("empty", ""),
    ("spaces_only", "    "),
    ("indentation_and_spaces", "    I want  a hat."),
    ("tab", "I\twant a hat."),
    # These differ only at the end: a newline versus a backslash followed by n.
    ("real_newline", "  I want a hat.\n"),
    ("literal_backslash_n", r"  I want a hat.\n"),
]


def main():
    vocab, merges = load_tokenizer(get_tokenizer_path(1500))
    unk_id = vocab["<UNK>"]

    # Check that our invented words really are absent from the training text.
    train_path = DATASETS_DIR / "alice_train.txt"
    training_text = None
    if train_path.is_file():
        training_text = train_path.read_text(encoding="utf-8")
    else:
        print("alice_train.txt missing. Training-text matches will be marked N/A.")

    rows = []
    total_tokens = 0
    total_unknowns = 0
    successful = 0

    for case, text in CASES:
        # Preserve all whitespace and compare without adding BOS, EOS or padding.
        token_ids = encode(text, vocab, merges, add_special_tokens=False)
        decoded_text = decode(vocab, merges, token_ids)
        exact = decoded_text == text

        token_count = len(token_ids)
        unk_count = token_ids.count(unk_id)
        # Empty input has no tokens, so its unknown-token rate is undefined.
        unk_pct = round(100 * unk_count / token_count, 2) if token_count else "N/A"

        in_training = "N/A"
        if training_text is not None and text:
            in_training = text in training_text

        # repr makes leading spaces, tabs, newlines and literal backslashes visible.
        rows.append([case, repr(text), in_training, token_ids, token_count,
                     unk_count, unk_pct, repr(decoded_text), exact])

        total_tokens += token_count
        total_unknowns += unk_count
        if exact:
            successful += 1

        print(f"{case:<24} Tokens: {token_count:>2}   <UNK>: {unk_count}   Exact: {exact}")

    output = Path(__file__).parent / "results" / "experiment_4.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "input_repr", "substring_in_training", "token_ids",
                         "tokens", "unk_count", "unk_pct", "decoded_repr", "exact_round_trip"])
        writer.writerows(rows)

    print(f"\nExact reconstruction: {successful}/{len(CASES)} ({successful / len(CASES):.2%})")
    print(f"Total tokens: {total_tokens}")
    # Each token contributes equally, even when test cases have different lengths.
    if total_tokens:
        print(f"Unknown tokens: {total_unknowns}/{total_tokens} ({total_unknowns / total_tokens:.2%})")
    else:
        print("Unknown-token rate: N/A")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
