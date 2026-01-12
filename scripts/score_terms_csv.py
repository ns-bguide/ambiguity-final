#!/usr/bin/env python3
"""Score terms for ambiguity from a CSV and append results.

Example:
  .venv/bin/python scripts/score_terms_csv.py \
    --lang-code en \
    --input-csv data/input_tests/drug_names_combined_agg.csv \
    --term-column Term \
    --output outputs/drug_names_combined_agg_scored.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# Allow running as a script without installed package
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ambiguity.scorer import TermAmbiguityScorer  # type: ignore

LOGGER = logging.getLogger("score_terms_csv")


def main() -> int:
    parser = argparse.ArgumentParser(description="Append ambiguity classification to an input CSV")
    parser.add_argument("--lang-code", default="en", help="Language code, e.g., en")
    parser.add_argument("--input-csv", required=True, help="Path to input CSV file")
    parser.add_argument("--term-column", default="Term", help="Column name containing terms to classify")
    parser.add_argument("--output", required=True, help="Path to output CSV (will include original columns + new classification)")
    parser.add_argument("--lexicon", help="Optional path to a custom processed lexicon Parquet file")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    input_path = Path(args.input_csv)
    output_path = Path(args.output)

    if not input_path.exists():
        LOGGER.error("Input CSV does not exist: %s", input_path)
        return 2

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        LOGGER.error("Failed to read CSV: %s", e)
        return 2

    if args.term_column not in df.columns:
        LOGGER.error("Column '%s' not found in %s. Available: %s", args.term_column, input_path, list(df.columns))
        return 2

    terms = df[args.term_column].astype(str).tolist()

    # Allow overriding the lexicon path when provided
    if args.lexicon:
        from language_resources import LanguageResources  # type: ignore
        from ambiguity.scorer import AmbiguityModelEN  # type: ignore
        resources = LanguageResources(args.lang_code, lexicon_path=args.lexicon)
        model = AmbiguityModelEN(resources)
        results = model.score_terms(terms)
    else:
        scorer = TermAmbiguityScorer(args.lang_code)
        results = scorer.score_terms(terms)

    # Align results to row order
    labels = [r.get("label") for r in results]
    scores = [r.get("score") for r in results]

    # Build explanation based on winner signals and contribution, mirroring scripts/score_terms.py
    winner_signals_list: list[str] = []
    winner_contrib_list: list[float | None] = []
    for r in results:
        dbg = r.get("debug", {}) or {}
        signals = dbg.get("signals", {}) or {}
        class_scores = dbg.get("scores", {}) or {}
        label = r.get("label")
        winner_keys: list[str] = []
        if label == "likely ambiguous":
            winner_keys = ["freq_common", "nlex_common", "in_wordfreq", "wiki_entries", "len_short", "len_alpha"]
        elif label == "need review":
            winner_keys = ["wiki_views", "wiki_edits"]
        elif label == "likely unambiguous":
            winner_keys = ["freq_rare", "nlex_zero", "len_long", "single_entry"]
        active = [k for k in winner_keys if signals.get(k)]
        winner_signals = "|".join(active) if active else ""
        if label == "need review":
            winner_contrib = class_scores.get("review")
        elif label == "likely ambiguous":
            winner_contrib = class_scores.get("ambiguous")
        else:
            winner_contrib = class_scores.get("unambiguous")
        winner_signals_list.append(winner_signals)
        winner_contrib_list.append(winner_contrib)

    df_out = df.copy()
    df_out["ambiguity_label"] = labels
    df_out["ambiguity_score"] = scores
    df_out["ambiguity_winner_signals"] = winner_signals_list
    df_out["ambiguity_winner_contrib"] = winner_contrib_list

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df_out.to_csv(output_path, index=False)
    except Exception as e:
        LOGGER.error("Failed to write output CSV: %s", e)
        return 2

    LOGGER.info("Wrote %d rows to %s", len(df_out), output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
