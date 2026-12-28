"""Provide a shared file selection menu for training and tokenization."""


def select_file(directory, pattern_filename, key=None):
    """Display matching files in sorted order and return the selected path.

    The optional key determines the display order. Return None if no files
    match, the selection is invalid, or the user cancels.
    """

    available_files = sorted(directory.glob(pattern_filename), key=key)

    if not available_files:
        print("No matching files found.")
        return None

    for index, file in enumerate(available_files, start=1):
        print(f"{index}. {file.name}")

    try:
        choice = int(input("Select file: "))

        if not 1 <= choice <= len(available_files):
            print("Please select a valid file index.")
            return None

    except ValueError:
        print("Please enter a valid integer.")
        return None

    except (EOFError, KeyboardInterrupt):
        print("\nOperation cancelled by user.")
        return None

    return available_files[choice - 1]
