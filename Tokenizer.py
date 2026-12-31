"""Load a trained BPE tokenizer, encode and decode text, and pad batches."""

import json

from config import MODELS_DIR
from tokenizer_utils import select_file


def merge_pair(corpus, pair, new_symbol):
    """Replace non-overlapping occurrences of the given pair from left to right."""

    result = []
    i = 0

    while i < len(corpus):
        if i < len(corpus) - 1 and corpus[i] == pair[0] and corpus[i+1] == pair[1]:
            result.append(new_symbol)
            # Consume both IDs so the next merge cannot reuse either one.
            i += 2
        else:
            result.append(corpus[i])
            i += 1
    return result


def encode(text, vocab, merges, add_special_tokens=False):
    """Convert text to token IDs using the learned merge rules.

    Map unseen characters to <UNK>. If add_special_tokens is True, wrap
    the resulting sequence with <BOS> and <EOS>.
    """

    unk_id = vocab["<UNK>"]
    token_ids = [vocab.get(char, unk_id) for char in text]

    # Apply rules in training order so competing merges keep their priority.
    for pair, new_id in merges.items():
        token_ids = merge_pair(token_ids, pair, new_id)

    if add_special_tokens:
        token_ids.insert(0, vocab["<BOS>"])
        token_ids.append(vocab["<EOS>"])

    return token_ids


def decode(vocab: dict, merges: dict, encoded_tokens: list, skip_special_tokens=True, return_reverse_vocab=False):
    """Reconstruct text from token IDs using the vocabulary and merge rules.

    By default, skip <BOS>, <EOS>, and <PAD>. Keep <UNK> visible because
    the original character cannot be recovered from its ID.
    """

    reverse_vocab = {}
    decoded_text: str = ""

    for char, token_id in vocab.items():
        reverse_vocab[token_id] = char

    # Earlier merges define the pieces needed to expand later tokens.
    for pair, new_id in merges.items():
        reverse_vocab[new_id] = reverse_vocab[pair[0]] + reverse_vocab[pair[1]]

    for token_id in encoded_tokens:
        if skip_special_tokens and token_id in (vocab["<BOS>"], vocab["<EOS>"], vocab["<PAD>"]):
            continue
        decoded_text += reverse_vocab[token_id]

    if return_reverse_vocab:
        return decoded_text, reverse_vocab

    return decoded_text

def decode_token(encoded_tokens: list, reverse_vocab: dict):
    """Return individual token pieces in their original encoded order."""

    token_pieces = []

    for token_id in encoded_tokens:
        token_pieces.append(reverse_vocab[token_id])

    return token_pieces


def pad_sequences(sequences, vocab):
    """Right-pad each sequence with <PAD> to match the longest in the batch."""

    padded_sequences = []
    if not sequences:
        return []

    longest_sequence = max(sequences, key=len)
    reference_length = len(longest_sequence)
    pad_id = vocab["<PAD>"]

    for sequence in sequences:
        padding_required = reference_length - len(sequence)
        padded_sequences.append(sequence + [pad_id] * padding_required)

    return padded_sequences


def deserialize_merges(serialized_merges):
    """Validate saved merge rows and restore the pair-to-ID mapping in order."""

    if not isinstance(serialized_merges, list):
        raise ValueError("Merges must be a list.")

    merges = {}

    for index, row in enumerate(serialized_merges, start=1):
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"Merge {index} must contain three IDs.")
        if any(type(value) is not int for value in row):
            raise ValueError(f"Merge {index} must use integer IDs.")
        left, right, new_id = row
        if (left, right) in merges:
            raise ValueError(f"Duplicate pair in merge {index}.")
        merges[(left, right)] = new_id
    return merges


def load_tokenizer(filename):
    """Load and validate the initial vocabulary and ordered merge rules from JSON."""

    with open(filename, "r", encoding="utf-8") as file:
        tokenizer_data = json.load(file)

    if not isinstance(tokenizer_data, dict):
        raise ValueError("Tokenizer data must be a JSON object.")

    vocab = tokenizer_data["Vocab"]

    if not isinstance(vocab, dict):
        raise ValueError("Vocab must be a dictionary.")

    for token in ("<PAD>", "<UNK>", "<BOS>", "<EOS>"):
        if token not in vocab:
            raise ValueError(f"Missing special token: {token}")

    known_ids = set()

    for token_id in vocab.values():
        if type(token_id) is not int or token_id < 0:
            raise ValueError("Vocabulary IDs must be non-negative integers.")
        if token_id in known_ids:
            raise ValueError(f"Duplicate vocabulary ID: {token_id}")
        known_ids.add(token_id)

    serialized_merges = tokenizer_data["Merges"]
    merges = deserialize_merges(serialized_merges)

    # A rule can reference only initial IDs or IDs defined by earlier rules.
    for (left, right), new_id in merges.items():
        if left not in known_ids or right not in known_ids:
            raise ValueError(f"Merge {new_id} uses an unknown token ID.")

        if new_id in known_ids:
            raise ValueError(f"Token ID {new_id} is already in use.")

        known_ids.add(new_id)

    return vocab, merges


def tokenizer_sort_key(path):
    """Return the numeric filename suffix, sorting nonnumeric suffixes last."""

    # For tokenizer_500.json, the stem is tokenizer_500 and the suffix is 500.
    suffix = path.stem.split("_")[-1]

    if suffix.isdecimal():
        return int(suffix)

    # Keep files such as tokenizer_backup.json after all numbered models.
    return float("inf")


def select_tokenizer():
    """Prompt for a saved tokenizer and return its path or None."""

    return select_file(
        MODELS_DIR,
        "tokenizer_*.json",
        key=tokenizer_sort_key
    )


def main():
    """Load a tokenizer and compare the decoded text with the original input."""

    try:
        selected_tokenizer = select_tokenizer()
        if selected_tokenizer is None:
            return

        vocab, merges = load_tokenizer(selected_tokenizer)

    except FileNotFoundError:
        print(f"{selected_tokenizer} not found. Please run train_tokenizer.py first.")
        return

    except json.JSONDecodeError:
        print("Vocabulary could not be decoded.")
        return

    except ValueError as e:
        print(f"Invalid tokenizer data: {e}")
        return

    except KeyError as e:
        print(f"Required key {e} is missing from tokenizer.json.")
        return

    try:
        text = input("Enter text: ")

    except (EOFError, KeyboardInterrupt):
        print("\nOperation cancelled by user.")
        return

    encoded_tokens = encode(text, vocab, merges)
    decoded_text, reversed_vocabulary = decode(vocab, merges, encoded_tokens, return_reverse_vocab=True)
    decoded_token = decode_token(encoded_tokens, reversed_vocabulary)

    print("Original text:", text)
    print("Encoded tokens:", encoded_tokens)
    print("Decoded text:", decoded_text)
    print("Token count:", len(encoded_tokens))
    print("Token pieces:", decoded_token)
    print("Round-trip successful:", text == decoded_text)


if __name__ == "__main__":
    main()
