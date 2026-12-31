from Tokenizer import load_tokenizer, encode, decode
from config import get_tokenizer_path
from experiment_2 import CASES

vocab, merges = load_tokenizer(get_tokenizer_path(1500))

broken_merges = dict(reversed(merges.items()))

for case, text in CASES:
    normal_token_ids = encode(text, vocab, merges)

    broken_token_ids = encode(text, vocab, broken_merges)

    print("Test case:", case)
    print("Segmentation changed:", normal_token_ids != broken_token_ids)
    print("Normal encoding:", normal_token_ids)
    print("Broken encoding:", broken_token_ids)

    normal_text = decode(vocab, merges, normal_token_ids)
    broken_text = decode(vocab, merges, broken_token_ids)

    print("Normal reconstruction:", normal_text == text)
    print("Broken reconstruction:", broken_text == text)

