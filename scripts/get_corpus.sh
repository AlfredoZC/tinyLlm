#!/usr/bin/env bash
# Download the Spanish Bible, Reina-Valera 1909 (public domain, eBible.org), into data/corpus.txt.
#
# Source: the "plain text canon only chapter files" edition, one file per chapter, already
# without verse numbers, footnotes or introductions. Each chapter file starts with two header
# lines (book name, chapter number) followed by one verse per line.
#
# Cleaning applied, so every byte that reaches the tokenizer is book text:
#   - the book name is kept once, as a title line before its first chapter;
#   - chapter number lines are dropped;
#   - byte order marks, carriage returns and surrounding spaces are removed;
#   - chapters are separated by one blank line.
#
# Idempotent: does nothing if the file already exists.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

output_file="data/corpus.txt"
source_url="https://ebible.org/Scriptures/spaRV1909_readaloud.zip"
# Checksum of the archive used to build the corpus of this project. A different archive still
# builds a corpus, but its numbers would not be comparable, so the script stops unless
# ALLOW_CHECKSUM_MISMATCH=1 is set.
expected_sha256="1c07130d0d3e73bf3e4cf33dba4361180ab9d4041983c17b9382a1f8ea47e565"

if [[ -s "${output_file}" ]]; then
  echo "${output_file} already exists ($(wc -c < "${output_file}") bytes), skipping download"
  exit 0
fi

mkdir -p data
archive_file="$(mktemp)"
# A failed run must not leave a half-written corpus that the "already exists" check would accept later.
trap 'rm -f "${archive_file}" "${output_file}.tmp"' EXIT

curl --fail --silent --show-error --location --retry 3 "${source_url}" -o "${archive_file}"

actual_sha256="$(sha256sum "${archive_file}" | cut -d' ' -f1)"
if [[ "${actual_sha256}" != "${expected_sha256}" ]]; then
  echo "error: archive checksum ${actual_sha256} differs from the expected ${expected_sha256}" >&2
  if [[ "${ALLOW_CHECKSUM_MISMATCH:-0}" != "1" ]]; then
    echo "The corpus would not be the one of this project (the reported numbers would not be comparable)." >&2
    echo "Run again with ALLOW_CHECKSUM_MISMATCH=1 to build it anyway." >&2
    exit 1
  fi
  echo "warning: ALLOW_CHECKSUM_MISMATCH=1, building the corpus from a different archive" >&2
fi

python3 - "${archive_file}" "${output_file}.tmp" <<'PYTHON'
import re
import sys
import zipfile

archive_path, output_path = sys.argv[1], sys.argv[2]

# Chapter files are named spaRV1909_<order>_<BOOK>_<chapter>_read.txt with zero-padded numbers,
# so sorting the names gives the canonical order. Order 000 is a note about the edition.
chapter_name = re.compile(r"spaRV1909_(\d{3})_([0-9A-Z]{3})_(\d+)_read\.txt$")

with zipfile.ZipFile(archive_path) as archive:
    chapter_files = sorted(
        name for name in archive.namelist()
        if (match := chapter_name.search(name)) and match.group(1) != "000"
    )
    chapters = []
    previous_book = None
    for name in chapter_files:
        book = chapter_name.search(name).group(2)
        text = archive.read(name).decode("utf-8-sig").replace("\r", "")
        lines = [line.strip() for line in text.split("\n")]
        book_title, verses = lines[0], [line for line in lines[2:] if line]
        if book != previous_book:
            verses.insert(0, book_title)
            previous_book = book
        chapters.append("\n".join(verses))

if len(chapters) != 1189:
    sys.exit(f"error: expected 1189 chapters, found {len(chapters)}")

with open(output_path, "w", encoding="utf-8", newline="\n") as output:
    output.write("\n\n".join(chapters) + "\n")
PYTHON

mv "${output_file}.tmp" "${output_file}"
echo "wrote ${output_file}: $(wc -c < "${output_file}") bytes"
