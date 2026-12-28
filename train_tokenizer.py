"""Train a character-level BPE tokenizer and save its vocabulary and merge rules."""

import json

from Tokenizer import merge_pair
from config import get_tokenizer_path, DATASETS_DIR
from tokenizer_utils import select_file


def build_vocab(corpus):
    """Return the initial vocabulary and the corpus as a list of character IDs."""

    vocab = {
        '<PAD>': 0,
        '<UNK>': 1,
        '<BOS>': 2,
        '<EOS>': 3
    }
    token_ids = []

    unique_chars = list(dict.fromkeys(corpus))
    # Sorting gives the same alphabet the same IDs regardless of input order.
    unique_chars.sort()

    for char in unique_chars:
        vocab[char] = len(vocab)

    for char in corpus:
        token_ids.append(vocab[char])

    return vocab, token_ids


def isolate_best_pair(corpus):
    """Return the most frequent adjacent pair of token IDs and its count.

    Return (None, 0) if the sequence contains fewer than two tokens.
    """

    # Count overlapping pairs too. For example, "aaa" contains two "aa" pairs.
    adjacent_pair = list(zip(corpus, corpus[1:]))
    pair_count = {}

    for pair in adjacent_pair:
        if pair in pair_count:
            pair_count[pair] += 1
        else:
            pair_count[pair] = 1

    if not pair_count:
        return None, 0

    max_occurrence = max(pair_count.values())
    best_pair = None

    # Break ties by choosing the smallest (left ID, right ID) pair.
    for pair in sorted(pair_count):
        if pair_count[pair] == max_occurrence:
            best_pair = pair
            break

    return best_pair, max_occurrence


def train(corpus, target_vocab_size):
    """Learn BPE merges until the vocabulary limit is reached or no pair repeats.

    Return the initial vocabulary, the merge rules in training order, and
    the final token IDs. The vocabulary limit includes the special tokens.
    """

    trained_vocab, token_ids = build_vocab(corpus)

    if target_vocab_size < len(trained_vocab):
        raise ValueError(f"Vocabulary size must be at least {len(trained_vocab)}")

    best, frequency = isolate_best_pair(token_ids)
    merges = {}
    # Each merge adds one ID while the initial vocabulary stays unchanged.
    next_id = len(trained_vocab)

    while frequency > 1 and next_id < target_vocab_size:
        token_ids = merge_pair(token_ids, best, next_id)
        merges[best] = next_id
        best, frequency = isolate_best_pair(token_ids)
        next_id += 1
    return trained_vocab, merges, token_ids


def serialize_merges(merges):
    """Convert merge rules to JSON-compatible rows in training order."""

    serialized_merges = []

    # JSON cannot use tuples as keys. Store [left ID, right ID, new ID] rows.
    for pair, new_id in merges.items():
        serialized_merges.append(list(pair) + [new_id])

    return serialized_merges


def save_tokenizer(vocab, merges, filename):
    """Save the initial vocabulary and ordered merge rules to a JSON file."""

    serialized_merges = serialize_merges(merges)

    tokenizer_data = {
        "Vocab": vocab,
        "Merges": serialized_merges
    }

    with open(filename, "w", encoding="utf-8") as file:
        json.dump(tokenizer_data, file, indent=4, ensure_ascii=False)


def main():
    """Train on a selected text file, save the tokenizer, and report token counts."""

    dataset_path = select_file(DATASETS_DIR, "*.txt")

    if dataset_path is None:
        return

    try:
        # Preserve line endings so each character remains available to the tokenizer.
        with open(dataset_path, "r", encoding="utf-8", newline="") as file:
            corpus = file.read()
    except FileNotFoundError:
        print("Training dataset not found.")
        return
    except UnicodeDecodeError:
        print("Training dataset must be UTF-8 encoded.")
        return

    if not corpus:
        print("Training corpus cannot be empty.")
        return

    try:
        target_vocab_size = int(input("Enter target vocabulary size: "))
    except ValueError:
        print("Vocabulary size must be an integer.")
        return
    except (EOFError, KeyboardInterrupt):
        print("\nOperation cancelled by user.")
        return

    try:
        vocab, merges, trained_tokens = train(corpus, target_vocab_size)
    except ValueError as e:
        print(f"Training failed: {e}")
        return

    try:
        tokenizer_path = get_tokenizer_path(target_vocab_size)
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        if tokenizer_path.exists():
            confirmation = input("Tokenizer already exists. Overwrite? (y/n): ").strip().lower()

            if confirmation not in ("y", "yes"):
                print("Existing tokenizer preserved.")
                return

        save_tokenizer(vocab, merges, tokenizer_path)

    except OSError as e:
        print(f"Failed to save tokenizer: {e}")
        return
    except (KeyboardInterrupt, EOFError):
        print("\nOperation cancelled by user.")
        return

    print(f"Training completed successfully at {tokenizer_path}!")
    print("\nTarget vocabulary size : ", target_vocab_size)
    print("Actual vocabulary size : ", (len(vocab) + len(merges)))
    print("Learned merge rules    : ", len(merges))
    print("Original token count   : ", len(corpus))
    print("Final token count      : ", len(trained_tokens))
    reduction = ((len(corpus) - len(trained_tokens)) * 100) / len(corpus)
    print(f"Token count reduction  : {reduction:.2f}%")


if __name__ == "__main__":
    main()
