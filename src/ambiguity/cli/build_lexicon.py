#!/usr/bin/env python3
"""Console script entry for building consolidated lexicons (package-native)."""

from __future__ import annotations

import argparse
from pathlib import Path

from language_resources.builder import build_lexicon


def main() -> int:
    p = argparse.ArgumentParser(description="Build consolidated lexicon for a target language")
    p.add_argument("--lang-code", required=True, help="Language code to process (e.g., en, pt)")
    p.add_argument("--output", default=None, help="Output Parquet path (defaults to data/processed/lexicon_<lang>.parquet)")
    p.add_argument("--wordfreq-top-n", type=int, default=1_500_000, help="Number of most frequent tokens to pull from wordfreq")
    p.add_argument("--hunspell-dir", default=None, help="Directory containing Hunspell .dic/.aff files")
    p.add_argument("--wiktionary", default=None, help="Path to Wiktionary JSONL dump")
    p.add_argument("--extra-txt-dir", default=None, help="Directory containing *.txt custom token lists")
    p.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = p.parse_args()

    output_path = Path(args.output) if args.output else Path(f"data/processed/lexicon_{args.lang_code}.parquet")
    build_lexicon(
        lang_code=args.lang_code.lower(),
        output_path=output_path,
        wordfreq_top_n=args.wordfreq_top_n,
        hunspell_dir=Path(args.hunspell_dir) if args.hunspell_dir else None,
        wiktionary=Path(args.wiktionary) if args.wiktionary else None,
        extra_txt_dir=Path(args.extra_txt_dir) if args.extra_txt_dir else None,
        verbose=bool(args.verbose),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
