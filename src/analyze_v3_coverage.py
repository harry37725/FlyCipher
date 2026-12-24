import json
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean

DATA_DIR = Path("data/flycipher_v3")

EPISODES_FILE = DATA_DIR / "episodes.jsonl"
LABELS_FILE = DATA_DIR / "query_labels.jsonl"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def symbol_description(char):
    code = ord(char)

    if code == 32:
        name = "SPACE"
    elif code == 10:
        name = "LINE FEED"
    elif code == 13:
        name = "CARRIAGE RETURN"
    elif code == 9:
        name = "TAB"
    elif code < 32 or code == 127:
        name = f"CONTROL U+{code:04X}"
    else:
        name = repr(char)

    return f"{name} (ASCII {code})"


def analyse_episode(episode, plaintext):
    support_cipher = episode["support_ciphertext"]
    support_plain = episode["support_plaintext"]
    query_cipher = episode["query_ciphertext"]

    if len(support_cipher) != len(support_plain):
        raise ValueError(
            f"Support length mismatch: {episode['episode_id']}"
        )

    if len(query_cipher) != len(plaintext):
        raise ValueError(
            f"Query/label length mismatch: {episode['episode_id']}"
        )

    # Build the mapping revealed by the support examples.
    cipher_to_plain = {}
    plain_to_cipher = {}

    for cipher_char, plain_char in zip(support_cipher, support_plain):
        if ord(cipher_char) > 127 or ord(plain_char) > 127:
            raise ValueError("Non-ASCII character found")

        if cipher_char in cipher_to_plain:
            if cipher_to_plain[cipher_char] != plain_char:
                raise ValueError(
                    f"Inconsistent cipher mapping in "
                    f"{episode['episode_id']}"
                )

        if plain_char in plain_to_cipher:
            if plain_to_cipher[plain_char] != cipher_char:
                raise ValueError(
                    f"Non-bijective support mapping in "
                    f"{episode['episode_id']}"
                )

        cipher_to_plain[cipher_char] = plain_char
        plain_to_cipher[plain_char] = cipher_char

    query_symbols = set(query_cipher)
    known_symbols = query_symbols.intersection(cipher_to_plain)
    unseen_symbols = query_symbols - known_symbols

    total_query_characters = len(query_cipher)

    known_positions = sum(
        1 for char in query_cipher
        if char in cipher_to_plain
    )

    distinct_coverage = (
        len(known_symbols) / len(query_symbols)
        if query_symbols else 0
    )

    character_coverage = (
        known_positions / total_query_characters
        if total_query_characters else 0
    )

    # Verify known support mappings against the hidden labels.
    correct_known_positions = sum(
        1
        for cipher_char, true_plain in zip(query_cipher, plaintext)
        if cipher_char in cipher_to_plain
        and cipher_to_plain[cipher_char] == true_plain
    )

    known_mapping_accuracy = (
        correct_known_positions / known_positions
        if known_positions else 0
    )

    return {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "query_characters": total_query_characters,
        "support_characters": len(support_cipher),
        "support_symbols": len(cipher_to_plain),
        "query_symbols": len(query_symbols),
        "known_symbols": len(known_symbols),
        "unseen_symbols": len(unseen_symbols),
        "distinct_coverage": distinct_coverage,
        "character_coverage": character_coverage,
        "known_mapping_accuracy": known_mapping_accuracy,
        "known_positions": known_positions,
        "unseen_characters": total_query_characters - known_positions,
        "unseen_symbol_set": unseen_symbols,
    }


def main():
    episodes = load_jsonl(EPISODES_FILE)
    labels = load_jsonl(LABELS_FILE)

    label_map = {
        item["episode_id"]: item["query_plaintext"]
        for item in labels
    }

    if len(label_map) != len(labels):
        raise ValueError("Duplicate episode IDs in query labels")

    if len(episodes) != len(labels):
        raise ValueError("Episode and label counts do not match")

    results = []

    for episode in episodes:
        episode_id = episode["episode_id"]

        if episode_id not in label_map:
            raise ValueError(f"Missing query label: {episode_id}")

        result = analyse_episode(
            episode,
            label_map[episode_id]
        )
        results.append(result)

    if set(label_map) != {e["episode_id"] for e in episodes}:
        raise ValueError("Episode/label IDs do not match exactly")

    print("\nFLYCIPHER V3 MAPPING COVERAGE")
    print("=" * 75)
    print(f"Episodes analysed: {len(results)}")
    print("Alphabet size:     128 ASCII characters")
    print("Support fraction:  5%")
    print("\nAll support mappings were checked against hidden query labels.")

    # Per-split statistics.
    by_split = defaultdict(list)

    for result in results:
        by_split[result["split"]].append(result)

    print("\nRESULTS BY SPLIT")
    print("=" * 75)

    header = (
        f"{'Split':12} {'Episodes':>8} "
        f"{'Distinct cov.':>14} {'Character cov.':>16} "
        f"{'Unseen chars':>13}"
    )
    print(header)
    print("-" * len(header))

    for split in ["train", "validation", "test", "benchmark"]:
        group = by_split[split]

        if not group:
            continue

        total_query = sum(r["query_characters"] for r in group)
        total_known = sum(r["known_positions"] for r in group)

        total_symbols = sum(r["query_symbols"] for r in group)
        total_known_symbols = sum(r["known_symbols"] for r in group)

        distinct_coverage = (
            total_known_symbols / total_symbols
            if total_symbols else 0
        )

        character_coverage = (
            total_known / total_query
            if total_query else 0
        )

        unseen_chars = total_query - total_known

        print(
            f"{split:12} {len(group):8d} "
            f"{distinct_coverage:13.2%} "
            f"{character_coverage:15.2%} "
            f"{unseen_chars:13,d}"
        )

    # Overall weighted coverage.
    total_query = sum(r["query_characters"] for r in results)
    total_known = sum(r["known_positions"] for r in results)
    total_symbols = sum(r["query_symbols"] for r in results)
    total_known_symbols = sum(r["known_symbols"] for r in results)

    print("\nOVERALL COVERAGE")
    print("=" * 75)
    print(f"Query characters:          {total_query:,}")
    print(f"Characters with known map: {total_known:,}")
    print(f"Characters without map:    {total_query - total_known:,}")
    print(
        f"Character coverage:        "
        f"{total_known / total_query:.2%}"
    )
    print(f"Distinct query symbols:    {total_symbols:,}")
    print(f"Distinct symbols known:    {total_known_symbols:,}")
    print(
        f"Distinct-symbol coverage:  "
        f"{total_known_symbols / total_symbols:.2%}"
    )

    # Check whether the known mappings are correct.
    accuracies = [r["known_mapping_accuracy"] for r in results]

    print("\nSUPPORT MAPPING VALIDATION")
    print("=" * 75)
    print(f"Mean known-mapping accuracy: {mean(accuracies):.2%}")
    print(
        "Expected result:             100.00% "
        "(the support is generated from the same key)"
    )

    # Worst-covered episodes.
    print("\nLOWEST CHARACTER-COVERAGE EPISODES")
    print("=" * 75)

    for r in sorted(results, key=lambda x: x["character_coverage"])[:10]:
        print(
            f"{r['episode_id']:20} "
            f"{r['split']:12} "
            f"coverage={r['character_coverage']:7.2%} "
            f"unseen={r['unseen_characters']:5,d} "
            f"symbols={r['unseen_symbols']:3d}"
        )

    # Aggregate unseen symbol frequencies.
    unseen_frequency = Counter()

    for r in results:
        unseen_frequency.update(r["unseen_symbol_set"])

    print("\nMOST FREQUENT UNSEEN SYMBOLS")
    print("=" * 75)

    for char, count in unseen_frequency.most_common(20):
        print(f"{symbol_description(char):30} {count:8,d} episodes")

    print("\nDIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()