from config import DATASETS_DIR

def prepare_dataset():
    """Seperate the original novel into training and help-out datasets."""

    raw_path = DATASETS_DIR / "alice_raw.txt"
    text = raw_path.read_text(encoding="utf-8-sig")

    lines = text.splitlines()

    # Locate standalone chapter headings to avoid the table of contents.
    start = lines.index("CHAPTER I.")
    split = lines.index("CHAPTER XI.", start + 1)
    end = lines.index("THE END", split + 1)

    training_text = "\n".join(lines[start:split]).rstrip("\n") + "\n"
    heldout_text = "\n".join(lines[split:end]).rstrip("\n") + "\n"

    initial_vocab_size = len(set(training_text)) + 4

    if initial_vocab_size > 100:
        raise ValueError("Initial vocabulary exceeds 100 tokens.")

    train_path = DATASETS_DIR / "alice_train.txt"
    heldout_path = DATASETS_DIR / "alice_heldout.txt"

    train_path.write_text(training_text, encoding="utf-8", newline="\n")
    heldout_path.write_text(heldout_text, encoding="utf-8", newline="\n")

    print("Training characters     :", len(training_text))
    print("Held-out characters     :", len(heldout_text))
    print("Training words          :", len(training_text.split()))
    print("Held-out words          :", len(heldout_text.split()))
    print("Unique training symbols :", len(set(training_text)))
    print("Initial vocabulary size :", initial_vocab_size)


if __name__ == "__main__":
    prepare_dataset()