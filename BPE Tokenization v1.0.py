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
    max_occurence = max(pair_count.values())

    best_pair = None
    for pair in sorted(pair_count):
        if pair_count[pair] == max_occurence:
            best_pair = pair
            break
    return best_pair, max_occurence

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

def train(tokens):
    trained_vocab, token_ids = build_vocab(tokens)
    best, frequency = isolate_best_pair(token_ids)

    merges = {}
    next_id = len(trained_vocab)
    while frequency > 1:
        token_ids = merge_pair(token_ids, best, next_id)
        merges[best] = next_id
        best, frequency = isolate_best_pair(token_ids)
        next_id += 1
    return trained_vocab, merges, token_ids

def build_vocab(tokens):
    vocab = {}
    token_ids = []

    unique_chars = list(dict.fromkeys(tokens))

    for i in range(len(unique_chars)):
        vocab[unique_chars[i]] = i
    for char in tokens:
        token_ids.append(vocab[char])

    return vocab, token_ids

def encode(text, vocab, merges):
    token_ids = []
    unk_id = len(vocab) + len(merges)
    for char in text:
        token_ids.append(vocab.get(char, unk_id))
    for pair, new_id in merges.items():
        token_ids = merge_pair(token_ids, pair, new_id)
    return token_ids

def decode(vocab, merges, encode_tokens):
    reverse_vocab = {}
    decoded_text = ""

    for char, token_id in vocab.items():
        reverse_vocab[token_id] = char

    for pair, new_id in merges.items():
        reverse_vocab[new_id] = reverse_vocab[pair[0]] + reverse_vocab[pair[1]]

    unk_id = len(vocab) + len(merges)
    reverse_vocab[unk_id] = "<UNK>"

    for token_id in encode_tokens:
        decoded_text += reverse_vocab[token_id]

    return decoded_text


# Training corpus

tokens = list("aaabdaaabac")

# Training

vocab, merges, trained_token = train(tokens)

# Encoding

text = input("Enter text:")
encode_tokens = encode(text, vocab, merges)

# Decoding

Decoded_text = decode(vocab, merges, encode_tokens)

print("Original text:", text)
print("Encoded tokens:", encode_tokens)
print("Decoded text:", Decoded_text)
print("Round-trip successful:", text == Decoded_text)

