from pathlib import Path
import argparse

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def decrypt(text, shift):
    result = []
    for char in text:
        if char.upper() in ALPHABET:
            index = (ord(char.upper()) - 65 - shift) % 26
            decoded = ALPHABET[index]
            result.append(decoded if char.isupper() else decoded.lower())
        else:
            result.append(char)
    return "".join(result)

parser = argparse.ArgumentParser()
parser.add_argument("--ciphertext", required=True)
args = parser.parse_args()

text = Path(args.ciphertext).read_text(encoding="utf-8")

print("CAESAR BRUTE-FORCE RESULTS")
print("=" * 65)

for shift in range(26):
    print(f"\nDecrypt shift {shift:2}:")
    print(decrypt(text, shift))
