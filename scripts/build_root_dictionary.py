"""Build the pinned Russian MorphyNet family index, without text or API calls.

Only attested dataset edges are used; this script does not generate affix rules
or group words by substrings. Known false bridges are explicitly removed.
The adapted dataset retains MorphyNet's CC BY-SA 3.0 license.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REVISION = "757ca34fd13299e151a2da29f37326c737b02b5f"
SOURCE_URL = f"https://raw.githubusercontent.com/kbatsuren/MorphyNet/{REVISION}/rus/rus.derivational.v1.tsv"
SOURCE_SHA256 = "ad3c778df01ee168cb5fbebc25ef9d02195ce2337feb29e8b70405af4a6419a0"
WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*\Z")


def build(source: bytes) -> dict:
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source checksum mismatch; review an upstream update before use.")
    curation = json.loads((ROOT / "app/data/root_curation_ru.json").read_text(encoding="utf-8"))
    if curation["schema_version"] != 1:
        raise ValueError("Unknown curation schema.")
    blocked = {frozenset(item["pair"]) for item in curation["remove_edges"]}
    observed: set[frozenset[str]] = set()
    parents: dict[str, str] = {}

    def find(word: str) -> str:
        parents.setdefault(word, word)
        while parents[word] != word:
            parents[word] = parents[parents[word]]
            word = parents[word]
        return word

    source_rows = accepted_rows = 0
    for line in source.decode("utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) != 6 or parts[5] not in {"prefix", "suffix"}:
            raise ValueError("Unexpected source record.")
        source_rows += 1
        first, second = (word.casefold() for word in parts[:2])
        pair = frozenset((first, second))
        if pair in blocked:
            observed.add(pair)
            continue
        # Skip labels, accents and words outside this project's Russian alphabet.
        if not WORD.fullmatch(first) or not WORD.fullmatch(second) or first == second:
            continue
        a, b = find(first), find(second)
        parents[max(a, b)] = min(a, b)
        accepted_rows += 1
    if observed != blocked:
        raise ValueError("A curated edge is absent; check the pinned source and correction.")
    families: dict[str, list[str]] = defaultdict(list)
    for word in sorted(parents):
        families[find(word)].append(word)
    groups = sorted((words for words in families.values() if len(words) > 1))
    return {
        "schema_version": 1,
        "source": {
            "name": "MorphyNet Russian derivational v1",
            "authors": ["Khuyagbaatar Batsuren", "Gábor Bella", "Fausto Giunchiglia"],
            "repository": "https://github.com/kbatsuren/MorphyNet",
            "paper": "https://aclanthology.org/2021.sigmorphon-1.5/",
            "revision": REVISION, "url": SOURCE_URL, "sha256": SOURCE_SHA256,
            "license": "CC-BY-SA-3.0", "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
            "changes": "Casefolded Russian entries; excluded unsupported spelling; removed documented false bridges; grouped connected derivational links. Additional project families are loaded separately.",
        },
        "statistics": {"source_rows": source_rows, "accepted_rows": accepted_rows,
                       "families": len(groups), "lemmas": sum(map(len, groups)),
                       "removed_pairs": len(observed)},
        "families": groups,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Optional already downloaded pinned TSV")
    args = parser.parse_args()
    if args.source:
        source = args.source.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            source = response.read()
    result = build(source)
    # One family per line keeps the dataset small and makes changes reviewable.
    header = json.dumps({key: value for key, value in result.items() if key != "families"}, ensure_ascii=False, indent=2)
    groups = ",\n".join("    " + json.dumps(group, ensure_ascii=False) for group in result["families"])
    content = header[:-2] + ',\n  "families": [\n' + groups + '\n  ]\n}\n'
    (ROOT / "app/data/morphynet_ru.json").write_text(content, encoding="utf-8", newline="\n")
    print(json.dumps(result["statistics"]))


if __name__ == "__main__":
    main()
