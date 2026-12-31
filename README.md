# BPE Subword Tokenizer

## Overview

Ever wondered what a *token* actually is?

Consider the sentence **“I want a hat.”**

Four words. Thirteen characters. But how many tokens?

My tokenizer gave me **6 tokens**. I added one space after `want` and tried again. This time, I got **8**.

I built a tokenizer from scratch in Python and trained it on *Alice’s Adventures in Wonderland* to understand how it decides where to split a sentence.

## How does it work?

A token is a piece of text. It could be a letter, part of a word, a whole word or even a space. Each token has a number called its ID.

My tokenizer uses **Byte-Pair Encoding (BPE)**. Here’s how it learns.

1. Start with individual characters.
2. Count how often each pair of neighbouring tokens appears.
3. Merge the most frequent pair into a new token.
4. Repeat the last two steps until the vocabulary reaches the target size or no pair repeats.

So what happened to `want`? Here’s how my 1,500-token model split the sentence. Each `·` represents a space.

| Input | Token pieces | Count |
| --- | --- | ---: |
| `I·want·a·hat.` | `I·` `want` `·a·` `ha` `t` `.` | 6 |
| `I·want··a·hat.` | `I·` `wa` `n` `t·` `·a·` `ha` `t` `.` | 8 |

With the extra space, the `t` joined the space after it. That split `want` into three pieces instead of one. Both versions decoded back to the exact sentences I typed.

## Try it yourself

I used Python 3.12. Open a terminal in the project folder and run

```powershell
python Tokenizer.py
```

Choose `tokenizer_1500.json` and enter `I want a hat.` Try it again with the extra space. You’ll see the token IDs, the individual pieces and whether the decoded text matches your input.

To train your own tokenizer, put a UTF-8 text file in `datasets/` and run

```powershell
python train_tokenizer.py
```

Select your file and enter a target vocabulary size. The model is saved in `models/`. Models with the same target size share a filename, so check before overwriting one.

## What I found

### 1. Does a bigger vocabulary always help?

This was my favourite part of the project. I trained the tokenizer on the first 10 chapters of the book and kept the last two for testing.

![How vocabulary size affected token counts on the training and held-out chapters](results/bpe_compression.png)

Going from 100 to 500 vocabulary entries saved **7,399 tokens** on the last two chapters. Going from 2,000 to 5,968 saved only **1,164 more**, even though I added nearly ten times as many entries.

That’s where I saw **diminishing returns**. I had set the final target to 10,000, but training stopped at 5,968 because no pair repeated.

[View the measurements](results/experiment_1.csv)

### 2. Which tokenizer used the fewest tokens?

I compared my BPE tokenizer with character-level tokenization, whitespace splitting and tiktoken. Whitespace splitting used the fewest tokens, but it lost indentation and repeated spaces when I tried to rebuild the text.

[View the comparison](results/experiment_2.csv)

### 3. What if I reverse the merge order?

I reversed the order of the rules during encoding. Six of eight inputs split differently, and the total token count went from 53 to 60. The same six inputs still decoded correctly in both runs.

[View the results](results/experiment_3.csv)

### 4. What happens with an unfamiliar word?

I tried the made-up word `toothwant`. The tokenizer had never seen it, but it knew every letter and could rebuild the word. When I added a digit, `toothwant1` came back as `toothwant<UNK>`. The tokenizer used `<UNK>` because it had never seen the digit `1` during training.

[View all 11 test cases](results/experiment_4.csv)

## Run the experiments

The tokenizer itself uses only Python’s standard library. I used `tiktoken` for comparison. Run these commands from the project folder.

```powershell
python -m pip install -r requirements.txt
python experiment_1.py
python experiment_2.py
python experiment_3.py
python experiment_4.py
```

**Dataset** · Lewis Carroll, [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), Project Gutenberg.

**Dripta Bhattacharyya**
