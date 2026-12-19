#!/usr/bin/env python3
r"""Statistics of the training corpus quoted in docs/decisiones.md (D2, D3 and D4).

Word rule: the text is lowercased and a word is a maximal run of the letters of Spanish
([a-z] plus the accented vowels, ü, ñ and the circumflex vowels that appear in the corpus).
Digits, punctuation and spaces separate words. A different rule (for example \w+, which also
keeps digits and underscores together with letters) changes the counts by a few thousandths of a
percent, so the rule is part of the numbers.

Usage: python3 scripts/corpus_stats.py [corpus path]   (default: data/corpus.txt)
"""
import re
import sys
from collections import Counter

WORD = re.compile(r"[a-záéíóúüñâêîôû]+")
RANKS_TO_SHOW = (1, 100, 1000, 10000)
CATALOG_WORDS = 1024  # words that would fit in a 1024-token catalog


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "data/corpus.txt"
    with open(path, "rb") as corpus_file:
        raw = corpus_file.read()
    text = raw.decode("utf-8")

    two_byte_chars = sum(1 for char in text if len(char.encode("utf-8")) == 2)
    chapters = len([block for block in text.split("\n\n") if block.strip()])
    words = WORD.findall(text.lower())
    counts = Counter(words)
    by_frequency = sorted(counts.values(), reverse=True)

    print(f"file: {path}")
    print(f"bytes: {len(raw):,}")
    print(f"characters: {len(text):,}")
    print(f"characters of 2 bytes: {two_byte_chars:,}")
    print(f"chapters (blocks separated by a blank line): {chapters:,}")
    print(f"word rule: {WORD.pattern} on lowercased text")
    print(f"words: {len(words):,}")
    print(f"distinct words: {len(counts):,}")
    print(f"words that appear once: {sum(1 for c in counts.values() if c == 1):,}")
    print(f"words that appear fewer than 5 times: {sum(1 for c in counts.values() if c < 5):,}")
    covered = sum(by_frequency[:CATALOG_WORDS])
    print(f"coverage of the {CATALOG_WORDS} most common words: {100.0 * covered / len(words):.1f} %")
    for rank in RANKS_TO_SHOW:
        if rank <= len(by_frequency):
            print(f"occurrences of the word of rank {rank:,}: {by_frequency[rank - 1]:,}")
    print(f"occurrences of the character 'á': {text.count('á'):,}")


if __name__ == "__main__":
    main()
