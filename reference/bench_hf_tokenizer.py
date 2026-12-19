"""Hugging Face `tokenizers` reference for scenario S6: BPE training time (256, 512 and 768 merges) and encoding
throughput of the corpus, in the CSV format of bench/bench_common.h:

    scenario,case,mode,median,min,max,unit,runs,threads

It writes the same cases as bench/bench_tokenizer.cpp so the rows can be put next to cpu-seq, cpu-mt-N, gpu-naive
and gpu-opt. The library is the point of comparison of the report, not part of the engine.

Two modes are measured, because they are different jobs:
  hf-bytelevel-regex     ByteLevel with its default splitting regex (what the library is normally used with):
                         training and encoding of the whole corpus. Merges never cross a word, so every word is
                         encoded on its own. Its vocabulary is not ours (words, not the whole text), so only the speed
                         is comparable.
  hf-ourmerges-noregex   Encoding only, with OUR merges (data/tokenizer/merges.txt) loaded into the library and no
                         splitting regex: the text is one sequence and merges cross spaces and punctuation, the same
                         job as our tokenizer. The ids are compared with our tokens (data/train.bin and data/val.bin
                         joined) and the result is printed: the library applies merges by rank and ours applies one full
                         pass per merge (D11), so they are not guaranteed to be the same on runs like "aaaa".
                         --noregex-bytes N encodes only the first N bytes (0 = the whole corpus, the default).

Usage (venv with `tokenizers` installed):
  python reference/bench_hf_tokenizer.py [--corpus data/corpus.txt] [--merges data/tokenizer/merges.txt]
                                         [--runs 5] [--warmup 1] [--csv results/hf/tokenizer.csv]
                                         [--noregex-bytes 0] [--skip-training] [--skip-noregex]
"""

import argparse
import os
import statistics
import struct
import time

from tokenizers import Tokenizer, models, pre_tokenizers, trainers


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--merges", default="data/tokenizer/merges.txt")
    parser.add_argument("--noregex-bytes", type=int, default=0)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--csv", default="")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-noregex", action="store_true")
    return parser.parse_args()


def bytes_to_unicode():
    """The ByteLevel alphabet of the library (GPT-2): every byte value is one printable character."""
    printable = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) +
                 list(range(ord("®"), ord("ÿ") + 1)))
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {byte: chr(code) for byte, code in zip(printable, chars)}


def tokenizer_from_our_merges(path):
    """Our merges file ("left right" ids, line k defines token 256 + k) as a library tokenizer with the same ids."""
    alphabet = bytes_to_unicode()
    names = [alphabet[byte] for byte in range(256)]
    vocab = {name: byte for byte, name in enumerate(names)}
    merges = []
    with open(path, encoding="utf-8") as merges_file:
        for line in merges_file:
            left, right = (int(field) for field in line.split())
            merges.append((names[left], names[right]))
            names.append(names[left] + names[right])
            vocab[names[-1]] = len(names) - 1
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    return tokenizer


def train(text, merges):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=256 + merges, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator([text], trainer)
    return tokenizer


def measure(work, runs, warmup):
    for _ in range(warmup):
        work()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        work()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times), min(times), max(times)


def read_tokens(path):
    """A token file of apps/train_tokenizer: flat little-endian uint16."""
    with open(path, "rb") as token_file:
        data = token_file.read()
    return list(struct.unpack(f"<{len(data) // 2}H", data))


def main():
    args = parse_args()
    with open(args.corpus, encoding="utf-8") as corpus_file:
        text = corpus_file.read()
    rows = []

    def add(scenario, case, mode, stats, unit, runs):
        median, low, high = stats
        rows.append(f'{scenario},"{case}",{mode},{median:.6g},{low:.6g},{high:.6g},{unit},{runs},1')
        print(f"  {scenario:9s} {case:60s} {mode:22s} {median:14.3f} {unit}  (min {low:.3f}, max {high:.3f})", flush=True)

    def add_encoding(mode, tokenizer, subject, label):
        megabytes = len(subject.encode("utf-8")) / 1e6
        token_count = len(tokenizer.encode(subject).ids)
        case = f"BPE encoding, {label}, 768 merges"
        ms = measure(lambda: tokenizer.encode(subject), args.runs, args.warmup)
        add("tokenizer", case, mode, ms, "ms", args.runs)
        # Throughput from the same times: the fastest run is the highest rate, so min and max swap.
        add("tokenizer", case, mode, (megabytes * 1000.0 / ms[0], megabytes * 1000.0 / ms[2], megabytes * 1000.0 / ms[1]),
            "MB/s", args.runs)
        add("tokenizer", case, mode, (token_count * 1000.0 / ms[0], token_count * 1000.0 / ms[2],
                                      token_count * 1000.0 / ms[1]), "tokens/s", args.runs)

    megabytes = len(text.encode("utf-8")) / 1e6
    mode = "hf-bytelevel-regex"
    if not args.skip_training:
        for merges in (256, 512, 768):
            case = f"BPE training, {merges} merges (vocab {256 + merges}), {megabytes:.1f} MB"
            runs = min(args.runs, 3)
            add("S6" if merges == 768 else "tokenizer", case, mode, measure(lambda: train(text, merges), runs, 0), "ms", runs)
    add_encoding(mode, train(text, 768), text, f"{megabytes:.1f} MB")

    if not args.skip_noregex and os.path.exists(args.merges):
        subject = text if args.noregex_bytes <= 0 else (
            text.encode("utf-8")[:args.noregex_bytes].decode("utf-8", errors="ignore"))
        tokenizer = tokenizer_from_our_merges(args.merges)
        add_encoding("hf-ourmerges-noregex", tokenizer, subject, f"{len(subject.encode('utf-8')) / 1e6:.1f} MB")
        train_path = os.path.join(os.path.dirname(args.corpus), "train.bin")
        val_path = os.path.join(os.path.dirname(args.corpus), "val.bin")
        if subject is text and os.path.exists(train_path) and os.path.exists(val_path):
            ours = read_tokens(train_path) + read_tokens(val_path)
            theirs = tokenizer.encode(text).ids
            if ours == theirs:
                print("  the library's ids with our merges are identical to our tokens", flush=True)
            else:
                first = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
                print(f"  the library's ids with our merges differ from our tokens: {len(theirs)} against {len(ours)} "
                      f"tokens, first difference at position {first}", flush=True)

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        new_file = not os.path.exists(args.csv)
        with open(args.csv, "a", encoding="utf-8") as out:
            if new_file:
                out.write("scenario,case,mode,median,min,max,unit,runs,threads\n")
            out.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
