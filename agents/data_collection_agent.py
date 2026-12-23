
"""Agent 1: CSV validation, comment cleaning, and preprocessing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import pandas as pd


class DataCollectionAgent:
    """Load, validate, and clean YouTube comments."""

    TEXT_COLUMN_CANDIDATES = (
        "CommentText", "comment", "text", "cleaned_comment"
    )

    @staticmethod
    def clean_text(value: Any) -> str:
        """Clean raw text while preserving code, punctuation and negations."""

        text = str(value).lower()

        # Remove URLs
        text = re.sub(r"http\S+|www\S+", "", text)

        # Remove HTML tags without matching ordinary '<' comparisons
        text = re.sub(r"</?[A-Za-z][^>]*>", "", text)

        # Normalise whitespace and newlines
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def run(
        self,
        source: str | Path | BinaryIO | TextIO
    ) -> dict[str, Any]:

        # Load CSV
        try:
            raw_df = pd.read_csv(source, low_memory=False)
        except Exception as exc:
            raise ValueError(
                f"Agent 1 could not read the uploaded CSV: {exc}"
            ) from exc

        input_rows = len(raw_df)

        if raw_df.empty:
            raise ValueError("The uploaded CSV contains no rows.")

        # Identify comment text column
        text_column = next(
            (
                col for col in self.TEXT_COLUMN_CANDIDATES
                if col in raw_df.columns
            ),
            None
        )

        if text_column is None:
            raise ValueError(
                "No valid comment text column found."
            )

        comments = raw_df.copy()

        # Preserve original comment text
        comments = comments[
            comments[text_column].notna()
        ].copy()

        comments["CommentText"] = (
            comments[text_column].astype(str).str.strip()
        )

        comments = comments[
            comments["CommentText"].ne("")
        ].copy()

        rows_after_empty_removal = len(comments)

        # Reuse existing cleaned text if available.
        # This prevents cleaning test.csv comments twice.
        if "cleaned_comment" in comments.columns:

            comments["cleaned_comment"] = (
                comments["cleaned_comment"]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            # Clean only records without existing cleaned text
            missing_cleaned = (
                comments["cleaned_comment"].eq("")
            )

            comments.loc[missing_cleaned, "cleaned_comment"] = (
                comments.loc[missing_cleaned, "CommentText"]
                .apply(self.clean_text)
            )

        else:
            comments["cleaned_comment"] = (
                comments["CommentText"].apply(self.clean_text)
            )

        # Remove comments that remain empty after cleaning
        comments = comments[
            comments["cleaned_comment"].ne("")
        ].copy()

        rows_after_cleaning = len(comments)

        # Preserve all valid records, including repeated comments
        comments = comments.reset_index(drop=True)

        output_rows = len(comments)

        if output_rows == 0:
            raise ValueError(
                "No usable comments remained after cleaning."
            )

        # Create comment IDs only if they do not already exist
        if "comment_id" not in comments.columns:
            comments.insert(
                0,
                "comment_id",
                [
                    f"comment_{i:06d}"
                    for i in range(1, output_rows + 1)
                ]
            )

        # Standardise output columns while retaining other fields
        preferred = [
            "comment_id",
            "CommentText",
            "cleaned_comment"
        ]

        other_columns = [
            col for col in comments.columns
            if col not in preferred
        ]

        comments = comments[preferred + other_columns]

        return {
            "agent": "DataCollectionAgent",
            "status": "success",

            "summary": {
                "input_rows": input_rows,
                "rows_after_empty_removal": rows_after_empty_removal,
                "rows_after_cleaning": rows_after_cleaning,
                "output_rows": output_rows,
                "empty_or_missing_rows_removed": (
                    input_rows - rows_after_empty_removal
                ),
                "cleaning_rows_removed": (
                    rows_after_empty_removal - rows_after_cleaning
                ),
                "duplicate_rows_removed": 0,
                "source_text_column": text_column
            },

            "data": comments
        }
