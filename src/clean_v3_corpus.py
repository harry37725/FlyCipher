from pathlib import Path

SOURCE = Path("data/training_corpus")
DESTINATION = Path("data/training_corpus_ascii_v3")

REPLACEMENTS = {
    "é": "e",
    "—": "-",
}


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source directory not found: {SOURCE}")

    if DESTINATION.exists():
        raise FileExistsError(
            f"{DESTINATION} already exists. "
            "Rename or remove it before creating a fresh copy."
        )

    files_processed = 0
    replacements_made = 0

    for source_path in sorted(SOURCE.rglob("*.txt")):
        relative_path = source_path.relative_to(SOURCE)
        destination_path = DESTINATION / relative_path

        # Decode UTF-8 without changing the original files.
        original = source_path.read_bytes().decode("utf-8")
        cleaned = original

        for old, new in REPLACEMENTS.items():
            count = cleaned.count(old)
            cleaned = cleaned.replace(old, new)
            replacements_made += count

        # Refuse to write anything containing unexpected Unicode.
        non_ascii = [
            (i, char, ord(char))
            for i, char in enumerate(cleaned)
            if ord(char) > 127
        ]

        if non_ascii:
            raise ValueError(
                f"Unexpected non-ASCII character in {source_path}: "
                f"{non_ascii[:10]}"
            )

        destination_path.parent.mkdir(parents=True, exist_ok=True)
        destination_path.write_bytes(cleaned.encode("ascii"))

        files_processed += 1

    print("=" * 65)
    print("V3 ASCII CORPUS CLEANING")
    print("=" * 65)
    print(f"Source:              {SOURCE}")
    print(f"Destination:         {DESTINATION}")
    print(f"Files processed:     {files_processed}")
    print(f"Replacements made:   {replacements_made}")
    print("\nReplacement rules:")

    for old, new in REPLACEMENTS.items():
        print(f"  {old!r} -> {new!r}")

    print("\nOriginal corpus was not modified.")
    print("ASCII validation: PASSED")


if __name__ == "__main__":
    main()