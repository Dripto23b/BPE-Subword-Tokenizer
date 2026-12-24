def isolate_best_pair(tokens):
    adjacent_pair = list(zip(tokens, tokens[1:]))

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
    for pair in sorted(pair_count):
        if pair_count[pair] == max_occurrence:
            best_pair = pair
            break
    return best_pair, max_occurrence

def merge_pair(tokens, pair, new_symbol):
    result = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
            result.append(new_symbol)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result

def train(tokens, target_vocab_size):
    trained_vocab, token_ids = build_vocab(tokens)

    if target_vocab_size < len(trained_vocab):
        raise ValueError
    (
        f"Vocabulary size must be at least {len(trained_vocab)}"
    )

    best, frequency = isolate_best_pair(token_ids)

    merges = {}
    next_id = len(trained_vocab)
    while frequency > 1 and next_id < target_vocab_size:
        token_ids = merge_pair(token_ids, best, next_id)
        merges[best] = next_id
        best, frequency = isolate_best_pair(token_ids)
        next_id += 1
    return trained_vocab, merges, token_ids

def build_vocab(tokens):
    vocab = {
        '<PAD>': 0,
        '<UNK>': 1,
        '<BOS>': 2,
        '<EOS>': 3
        }
    token_ids = []

    unique_chars = list(dict.fromkeys(tokens))

    for char in unique_chars:
        vocab[char] = len(vocab)

    for char in tokens:
        token_ids.append(vocab[char])

    return vocab, token_ids

def encode(text, vocab, merges, add_special_tokens=False):
    token_ids = []
    unk_id = vocab["<UNK>"]
    for char in text:
        token_ids.append(vocab.get(char, unk_id))
    for pair, new_id in merges.items():
        token_ids = merge_pair(token_ids, pair, new_id)
    if add_special_tokens:
        token_ids.insert(0, vocab["<BOS>"])
        token_ids.append(vocab["<EOS>"])
    
    return token_ids

def decode(vocab, merges, encoded_tokens, skip_special_tokens=True):
    reverse_vocab = {}
    decoded_text = ""
    
    for char, token_id in vocab.items():
        reverse_vocab[token_id] = char

    for pair, new_id in merges.items():
        reverse_vocab[new_id] = reverse_vocab[pair[0]] + reverse_vocab[pair[1]]

    for token_id in encoded_tokens:
        if skip_special_tokens and token_id in (vocab["<BOS>"], vocab["<EOS>"], vocab["<PAD>"]):
            continue
        decoded_text += reverse_vocab[token_id]

    return decoded_text

def pad_sequences(sequences, vocab):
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


# Training corpus

tokens = list("aaabdaaabac")

# Training

target_vocab_size = int(input("Enter target vocabulary size: "))
vocab, merges, trained_tokens = train(tokens, target_vocab_size)

# Encoding

text = input("Enter text:")
encoded_tokens = encode(text, vocab, merges)

# Decoding

decoded_text = decode(vocab, merges, encoded_tokens)

print("Original text:", text)
print("Encoded tokens:", encoded_tokens)
print("Decoded text:", decoded_text)
print("Round-trip successful:", text == decoded_text)

