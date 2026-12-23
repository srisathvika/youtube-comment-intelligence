"""Agent 3: Discover recurring themes in YouTube comments using TF-IDF and NMF.

NMF is fitted on unique, non-empty cleaned comments so exact repeated records
cannot dominate topic discovery. Topic assignments are then mapped back to all
input records so downstream agents retain the original comments and sentiment.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


class TopicAnalysisAgent:
    """Discover topics and return topic assignments plus evidence summaries."""

    def __init__(self, num_topics: int = 5, top_words: int = 8):
        if num_topics < 2:
            raise ValueError("num_topics must be at least 2.")
        if top_words < 1:
            raise ValueError("top_words must be at least 1.")

        self.num_topics = num_topics
        self.top_words = top_words
        self.vectorizer: TfidfVectorizer | None = None
        self.model: NMF | None = None

    def run(self, comments_df: pd.DataFrame) -> dict[str, Any]:
        if "cleaned_comment" not in comments_df.columns:
            raise ValueError("Missing cleaned_comment column.")
        if comments_df.empty:
            raise ValueError("No comments were supplied for topic analysis.")

        # Keep every input record for downstream reporting.
        df = comments_df.copy().reset_index(drop=True)
        df["cleaned_comment"] = (
            df["cleaned_comment"].fillna("").astype(str).str.strip()
        )

        # Topic discovery should use one document per unique cleaned comment.
        topic_df = df.loc[df["cleaned_comment"].ne("")].drop_duplicates(
            subset=["cleaned_comment"], keep="first"
        ).reset_index(drop=True)

        print("Total input records:", len(df))
        print("Unique non-empty comments for topic modelling:", len(topic_df))

        if len(topic_df) < 3:
            raise ValueError(
                "At least 3 unique, non-empty comments are required for topic discovery. "
                f"Only {len(topic_df)} were found."
            )

        # Fit TF-IDF on unique comments, not the duplicate-heavy original table.
        small_dataset = len(topic_df) < 50
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1 if small_dataset else 2,
            max_df=1.0 if small_dataset else 0.95,
            dtype=np.float32,
        )

        try:
            X = self.vectorizer.fit_transform(topic_df["cleaned_comment"])
        except ValueError as exc:
            raise ValueError(
                "TF-IDF could not build a vocabulary from the supplied comments. "
                "Check that comments contain meaningful terms."
            ) from exc

        # Exclude documents with no usable terms (e.g. punctuation-only text).
        valid_rows = X.getnnz(axis=1) > 0
        unusable_count = int((~valid_rows).sum())
        topic_df = topic_df.loc[valid_rows].reset_index(drop=True)
        X = X[valid_rows]

        if len(topic_df) < 3 or X.shape[1] < 2:
            raise ValueError(
                "Not enough distinct comments or terms remain after TF-IDF filtering "
                "to discover meaningful topics."
            )

        actual_topics = min(self.num_topics, len(topic_df) - 1, X.shape[1])

        # Random initialisation with coordinate descent avoids the SVD-based
        # initialisation that previously produced numerical warnings.
        self.model = NMF(
            n_components=actual_topics,
            init="random",
            solver="cd",
            random_state=42,
            max_iter=500,
        )
        topic_scores = self.model.fit_transform(X)

        topic_df["Topic_ID"] = topic_scores.argmax(axis=1) + 1
        topic_df["Topic_Score"] = topic_scores.max(axis=1)

        # Map each unique comment's topic back to every original input record.
        topic_lookup = topic_df.set_index("cleaned_comment")[[
            "Topic_ID", "Topic_Score"
        ]]
        df = df.join(topic_lookup, on="cleaned_comment")
        df["Topic_ID"] = df["Topic_ID"].astype("Int64")

        feature_names = self.vectorizer.get_feature_names_out()
        topics: list[dict[str, Any]] = []

        for topic_index, component in enumerate(self.model.components_):
            topic_id = topic_index + 1
            top_indices = component.argsort()[-self.top_words:][::-1]
            keywords = feature_names[top_indices].tolist()

            # Use unique documents for topic evidence and topic-level sentiment.
            unique_topic_comments = topic_df[
                topic_df["Topic_ID"] == topic_id
            ]
            all_topic_records = df[df["Topic_ID"] == topic_id]

            representative_comments = unique_topic_comments.nlargest(
                3, "Topic_Score"
            )
            evidence_columns = [
                col for col in ["comment_id", "CommentText"]
                if col in representative_comments.columns
            ]

            topic_info: dict[str, Any] = {
                "topic_id": topic_id,
                "keywords": keywords,
                # comment_count remains available for compatibility with Agent 4;
                # it counts unique documents used to discover the topic.
                "comment_count": int(len(unique_topic_comments)),
                "unique_comment_count": int(len(unique_topic_comments)),
                "record_count": int(len(all_topic_records)),
                "representative_comments": representative_comments[
                    evidence_columns
                ].to_dict("records"),
            }

            if "Predicted_Sentiment" in topic_df.columns:
                # Distribution is calculated over unique comments so duplicates
                # do not inflate the apparent sentiment mix for a topic.
                topic_info["sentiment_distribution"] = (
                    unique_topic_comments["Predicted_Sentiment"]
                    .value_counts()
                    .to_dict()
                )
                topic_info["sentiment_distribution_unique_comments"] = (
                    topic_info["sentiment_distribution"]
                )

            topics.append(topic_info)

        # Provide both unique-document counts and original-record counts;
        # these can differ substantially when the source has repeated comments.
        unique_topic_distribution = (
            topic_df["Topic_ID"].value_counts().sort_index().to_dict()
        )
        record_topic_distribution = (
            df["Topic_ID"].value_counts().sort_index().to_dict()
        )

        summary = {
            "total_input_records": int(len(df)),
            "unique_comments_modelled": int(len(topic_df)),
            "empty_or_unusable_comments_excluded_from_topics": unusable_count,
            "number_of_topics": int(actual_topics),
            "topic_distribution_unique_comments": unique_topic_distribution,
            "topic_distribution_all_records": record_topic_distribution,
            "topics": topics,
            "topic_quality_note": (
                "Topic keywords and representative comments are derived from unique comments. "
                "Manual review is still required to assess topic coherence."
            ),
        }

        return {
            "agent": "TopicAnalysisAgent",
            "status": "success",
            "data": df,
            "unique_topic_data": topic_df,
            "summary": summary,
        }
