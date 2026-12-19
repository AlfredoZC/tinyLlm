"""Converts reference.json (written by reference/export.py) into reference.txt, a plain text
file the C++ tests read with std::ifstream, so the engine needs no JSON parser.

    python scripts/reference_to_text.py export/trained

Format (whitespace separated):
    config <vocab_size> <d_model> <n_layers> <n_heads> <context> <conv_width> <window>
    entries <count>
    then, for each entry:
    prompt <n> <token ids ...>
    logits <vocab_size> <values ...>     (logits of the last prompt position, 9 digits: exact for float32)
    greedy <n> <token ids ...>           (greedy tokens computed with the KV cache)

Only the standard library is needed.
"""

import json
import os
import sys


def convert(directory):
    with open(os.path.join(directory, "reference.json")) as f:
        reference = json.load(f)
    cfg = reference["config"]
    lines = [
        "config {vocab_size} {d_model} {n_layers} {n_heads} {context} {conv_width} {window}".format(**cfg),
        "entries {}".format(len(reference["entries"])),
    ]
    for entry in reference["entries"]:
        lines.append("prompt {} {}".format(len(entry["prompt"]), " ".join(str(t) for t in entry["prompt"])))
        lines.append("logits {} {}".format(len(entry["last_logits"]), " ".join("%.9g" % v for v in entry["last_logits"])))
        lines.append("greedy {} {}".format(len(entry["greedy"]), " ".join(str(t) for t in entry["greedy"])))
    path = os.path.join(directory, "reference.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: reference_to_text.py <export directory>")
    convert(sys.argv[1])
