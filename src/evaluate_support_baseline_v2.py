import json
import re
from pathlib import Path

ROOT = Path("data/flycipher_v2")
FRACTIONS = (1, 2, 5, 10, 15, 20, 35)
SPLITS = ("validation", "test", "benchmark")


def letters(text):
    return "".join(
        c for c in text.upper()
        if c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )


def split_at_fraction(text, fraction):
    words = list(re.finditer(r"\S+", text))

    if len(words) < 2:
        return text, ""

    total = len(letters(text))
    target = total * fraction / 100

    best_pos = words[1].start()
    best_difference = float("inf")

    for word in words[1:]:
        pos = word.start()
        difference = abs(len(letters(text[:pos])) - target)

        if difference < best_difference:
            best_difference = difference
            best_pos = pos

    return text[:best_pos], text[best_pos:]


def build_mapping(ciphertext, plaintext):
    cipher = letters(ciphertext)
    plain = letters(plaintext)

    if len(cipher) != len(plain):
        raise ValueError("Support ciphertext/plaintext length mismatch")

    forward = {}
    reverse = {}
    conflicts = set()

    for c, p in zip(cipher, plain):
        if c in forward and forward[c] != p:
            conflicts.add(c)
        elif p in reverse and reverse[p] != c:
            conflicts.add(c)

        forward[c] = p
        reverse[p] = c

    for c in conflicts:
        forward.pop(c, None)

    return forward, len(conflicts)


def evaluate_episode(ep, query_plaintext, fraction):
    full_cipher = ep["support_ciphertext"] + ep["query_ciphertext"]
    full_plain = ep["support_plaintext"] + query_plaintext

    if len(letters(full_cipher)) != len(letters(full_plain)):
        raise ValueError(f"Full passage length mismatch: {ep['episode_id']}")

    support_c, query_c = split_at_fraction(full_cipher, fraction)
    support_p, _ = split_at_fraction(full_plain, fraction)

    support_letters = letters(support_c)
    query_letters = letters(query_c)
    target_letters = letters(full_plain[len(full_plain[:len(support_c)]):])

    # Use the same character boundary for plaintext and ciphertext.
    # This preserves the original aligned letter sequence.
    _, query_p = split_at_fraction(full_plain, fraction)
    target_letters = letters(query_p)

    if len(query_letters) != len(target_letters):
        raise ValueError(
            f"Query length mismatch in {ep['episode_id']}: "
            f"{len(query_letters)} vs {len(target_letters)}"
        )

    mapping, conflicts = build_mapping(support_c, support_p)

    predictions = [mapping.get(c, "?") for c in query_letters]

    known = sum(p != "?" for p in predictions)
    correct = sum(
        pred == actual
        for pred, actual in zip(predictions, target_letters)
    )

    total = len(target_letters)

    return {
        "support_letters": len(support_letters),
        "query_letters": total,
        "known": known,
        "correct": correct,
        "conflicts": conflicts,
    }


def main():
    for split in SPLITS:
        folder = ROOT / split

        if not folder.exists():
            continue

        episodes = [
            json.loads(line)
            for line in (folder / "episodes.jsonl").read_text().splitlines()
        ]

        labels = {
            item["episode_id"]: item["query_plaintext"]
            for item in (
                json.loads(line)
                for line in (folder / "query_labels.jsonl").read_text().splitlines()
            )
        }

        print(f"\n{split.upper()}")
        print("=" * 78)
        print(
            f"{'Support':>8} {'Query letters':>15} "
            f"{'Coverage':>12} {'Accuracy':>12} "
            f"{'Known accuracy':>16} {'Conflicts':>11}"
        )

        for fraction in FRACTIONS:
            totals = {
                "query": 0,
                "known": 0,
                "correct": 0,
                "known_correct": 0,
                "conflicts": 0,
            }

            for ep in episodes:
                result = evaluate_episode(
                    ep,
                    labels[ep["episode_id"]],
                    fraction,
                )

                totals["query"] += result["query_letters"]
                totals["known"] += result["known"]
                totals["correct"] += result["correct"]
                totals["conflicts"] += result["conflicts"]

            query = totals["query"]
            known = totals["known"]
            correct = totals["correct"]

            coverage = 100 * known / max(1, query)
            accuracy = 100 * correct / max(1, query)
            known_accuracy = 100 * correct / max(1, known)

            print(
                f"{fraction:>7}% "
                f"{query:>15,} "
                f"{coverage:>11.2f}% "
                f"{accuracy:>11.2f}% "
                f"{known_accuracy:>15.2f}% "
                f"{totals['conflicts']:>11}"
            )


if __name__ == "__main__":
    main()
