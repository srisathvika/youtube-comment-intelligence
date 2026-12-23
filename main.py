
"""
Central Coordinator - YouTube Comment Intelligence System

Coordinates four agents:
1. Data Collection Agent
2. Sentiment Analysis Agent
3. Topic Analysis Agent
4. Decision and Reporting Agent

By default, topic modelling uses all unique, non-empty comments.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union, BinaryIO, TextIO

import numpy as np
import pandas as pd

from agents.data_collection_agent import DataCollectionAgent
from agents.sentiment_analysis_agent import SentimentAnalysisAgent
from agents.topic_analysis_agent import TopicAnalysisAgent
from agents.decision_reporting_agent import DecisionReportingAgent


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


# --------------------------------------------------
# JSON SERIALISATION
# --------------------------------------------------

def json_default(value: Any):

    """Convert NumPy and Pandas values into JSON-compatible values."""

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if value is pd.NA:
        return None

    raise TypeError(
        "Object of type {} is not JSON serializable".format(
            type(value).__name__
        )
    )


# --------------------------------------------------
# CENTRAL COORDINATOR
# --------------------------------------------------

class YouTubeCommentCoordinator:

    """Coordinate all four AI agents."""

    def __init__(
        self,
        confidence_threshold=0.55,
        min_topic_support=10,
        num_topics=3,
        top_words=5,
        max_topic_documents=None,
        random_state=42,
        output_dir=DEFAULT_OUTPUT_DIR
    ):

        if not 0 < confidence_threshold <= 1:
            raise ValueError(
                "Confidence threshold must be between 0 and 1."
            )

        if min_topic_support < 1:
            raise ValueError(
                "Minimum topic support must be at least 1."
            )

        if (
            max_topic_documents is not None
            and max_topic_documents < 3
        ):
            raise ValueError(
                "Topic document limit must be at least 3."
            )

        # Initialise Agent 1
        self.agent1 = DataCollectionAgent()

        # Initialise Agent 2
        self.agent2 = SentimentAnalysisAgent(
            confidence_threshold=confidence_threshold
        )

        # Initialise Agent 3
        self.agent3 = TopicAnalysisAgent(
            num_topics=num_topics,
            top_words=top_words
        )

        # Initialise Agent 4
        self.agent4 = DecisionReportingAgent(
            confidence_threshold=confidence_threshold,
            min_topic_support=min_topic_support
        )

        self.max_topic_documents = max_topic_documents
        self.random_state = random_state

        self.output_dir = Path(output_dir)

        if not self.output_dir.is_absolute():
            self.output_dir = PROJECT_ROOT / self.output_dir

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------
    # MAIN EXECUTION PIPELINE
    # --------------------------------------------------

    def run(self, source):

        stage_times = {}

        overall_start = time.perf_counter()

        # ==========================================
        # AGENT 1: DATA COLLECTION AND PREPROCESSING
        # ==========================================

        print("\n" + "=" * 55)
        print("AGENT 1 - DATA COLLECTION AND PREPROCESSING")
        print("=" * 55)

        started = time.perf_counter()

        collection_result = self.agent1.run(source)

        stage_times["agent_1_seconds"] = round(
            time.perf_counter() - started, 4
        )

        clean_comments = collection_result["data"]

        if clean_comments.empty:
            raise ValueError(
                "Agent 1 returned no valid comments."
            )

        print(collection_result["summary"])

        # ==========================================
        # AGENT 2: SENTIMENT ANALYSIS
        # ==========================================

        print("\n" + "=" * 55)
        print("AGENT 2 - SENTIMENT ANALYSIS")
        print("=" * 55)

        started = time.perf_counter()

        sentiment_result = self.agent2.run(
            clean_comments
        )

        stage_times["agent_2_seconds"] = round(
            time.perf_counter() - started, 4
        )

        sentiment_data = sentiment_result["data"]

        if sentiment_data.empty:
            raise ValueError(
                "Agent 2 returned no predictions."
            )

        print(sentiment_result["summary"])

        # ==========================================
        # PREPARE INPUT FOR AGENT 3
        # ==========================================

        print("\nPreparing unique comments for topic modelling...")

        topic_candidates = sentiment_data.copy()

        topic_candidates["cleaned_comment"] = (
            topic_candidates["cleaned_comment"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        # Remove empty comments and exact duplicate
        # cleaned text for topic discovery only.

        topic_candidates = topic_candidates[
            topic_candidates["cleaned_comment"].ne("")
        ].drop_duplicates(
            subset=["cleaned_comment"],
            keep="first"
        )

        unique_topic_count = len(topic_candidates)

        if unique_topic_count < 3:
            raise ValueError(
                "At least three unique comments are required "
                "for topic modelling."
            )

        # By default use every unique comment.
        # A limit applies only when explicitly supplied.

        if (
            self.max_topic_documents is not None
            and unique_topic_count > self.max_topic_documents
        ):

            topic_input = topic_candidates.sample(
                n=self.max_topic_documents,
                random_state=self.random_state
            ).reset_index(drop=True)

            topic_selection_method = "random_sample"

        else:

            topic_input = topic_candidates.reset_index(
                drop=True
            )

            topic_selection_method = "all_unique_comments"

        # Do not expose ground-truth labels to
        # downstream analysis agents.

        topic_input = topic_input.drop(
            columns=["Sentiment"],
            errors="ignore"
        )

        # ==========================================
        # AGENT 3: TOPIC AND TREND ANALYSIS
        # ==========================================

        print("\n" + "=" * 55)
        print("AGENT 3 - TOPIC AND TREND ANALYSIS")
        print("=" * 55)

        print(
            "Unique comments selected for topic modelling:",
            len(topic_input)
        )

        started = time.perf_counter()

        topic_result = self.agent3.run(
            topic_input
        )

        stage_times["agent_3_seconds"] = round(
            time.perf_counter() - started, 4
        )

        print(topic_result["summary"])

        # ==========================================
        # AGENT 4: DECISION AND REPORTING
        # ==========================================

        print("\n" + "=" * 55)
        print("AGENT 4 - DECISION AND REPORTING")
        print("=" * 55)

        started = time.perf_counter()

        print("\nDEBUG - Agent communication check")
        print("Agent 2 records:", len(sentiment_result["data"]))
        print("Agent 3 records:", len(topic_result["data"]))
        print(
    "Agent 3 topic summary:",
    topic_result["summary"]["topic_distribution_all_records"]
)

        decision_result = self.agent4.run(
            sentiment_result,
            topic_result
        )

        stage_times["agent_4_seconds"] = round(
            time.perf_counter() - started, 4
        )

        print(decision_result["summary"])

        # ==========================================
        # MAP TOPIC RESULTS TO ALL COMMENTS
        # ==========================================

        topic_assignments = topic_result["data"]

        topic_columns = [
            "cleaned_comment",
            "Topic_ID",
            "Topic_Score"
        ]

        topic_lookup = topic_assignments[
            topic_columns
        ].drop_duplicates(
            subset=["cleaned_comment"],
            keep="first"
        )

        final_results = sentiment_data.merge(
            topic_lookup,
            on="cleaned_comment",
            how="left",
            validate="many_to_one"
        )

        # ==========================================
        # EXECUTION METADATA
        # ==========================================

        total_seconds = round(
            time.perf_counter() - overall_start, 4
        )

        stage_times["total_pipeline_seconds"] = total_seconds

        run_metadata = {

            "run_timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "valid_comments_processed": len(sentiment_data),

            "unique_comments_available_for_topics": (
                unique_topic_count
            ),

            "comments_selected_for_topic_modelling": (
                len(topic_input)
            ),

            "comments_actually_modelled": (
                topic_result["summary"][
                    "unique_comments_modelled"
                ]
            ),

            "topic_document_limit": self.max_topic_documents,

            "topic_selection_method": topic_selection_method,

            "number_of_topics": (
                topic_result["summary"]["number_of_topics"]
            ),

            "stage_times_seconds": stage_times,

            "topic_scope_note": (
                "Sentiment analysis was performed on all valid "
                "comments. Topic discovery used unique, non-empty "
                "comments. Repeated comments were preserved for "
                "sentiment analysis but not allowed to dominate "
                "topic discovery."
            )
        }

        # ==========================================
        # SAVE RESULTS
        # ==========================================

        predictions_path = self.output_dir / "pipeline_results.csv"

        topics_path = self.output_dir / "topic_analysis.csv"

        report_path = (
            self.output_dir / "audience_insights_report.json"
        )

        metadata_path = (
            self.output_dir / "pipeline_metadata.json"
        )

        final_results.to_csv(
            predictions_path,
            index=False
        )

        topic_result["data"].to_csv(
            topics_path,
            index=False
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                decision_result,
                file,
                indent=4,
                ensure_ascii=False,
                default=json_default
            )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                run_metadata,
                file,
                indent=4,
                ensure_ascii=False,
                default=json_default
            )

        # ==========================================
        # FINAL OUTPUT
        # ==========================================

        print("\n" + "=" * 55)
        print("MULTI-AGENT PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 55)

        print("\nExecution times:")
        print(stage_times)

        print("\nSaved outputs:")

        print(predictions_path)
        print(topics_path)
        print(report_path)
        print(metadata_path)

        return {

            "status": "success",

            "agent_1": collection_result["summary"],

            "agent_2": sentiment_result["summary"],

            "agent_3": topic_result["summary"],

            "agent_4": decision_result,

            "metadata": run_metadata,

            "results": final_results,

            "topic_results": topic_result["data"],

            "output_paths": {
                "pipeline_results": str(predictions_path),
                "topic_analysis": str(topics_path),
                "audience_insights_report": str(report_path),
                "pipeline_metadata": str(metadata_path)
            }
        }


# --------------------------------------------------
# COMMAND LINE INTERFACE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "YouTube Comment Intelligence "
            "Multi-Agent AI System"
        )
    )

    parser.add_argument(
        "csv",
        help="Path to the input YouTube comments CSV."
    )

    parser.add_argument(
        "--max-topic-documents",
        type=int,
        default=None,
        help=(
            "Optional maximum unique comments for topic "
            "modelling. Default: use all unique comments."
        )
    )

    parser.add_argument(
        "--num-topics",
        type=int,
        default=3,
        help="Number of topics to discover. Default: 3."
    )

    parser.add_argument(
        "--top-words",
        type=int,
        default=5,
        help="Number of keywords per topic. Default: 5."
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.55,
        help="Confidence threshold for review. Default: 0.55."
    )

    parser.add_argument(
        "--min-topic-support",
        type=int,
        default=10,
        help="Minimum comments required per topic."
    )

    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for generated output files."
    )

    args = parser.parse_args()

    coordinator = YouTubeCommentCoordinator(

        confidence_threshold=args.confidence_threshold,

        min_topic_support=args.min_topic_support,

        num_topics=args.num_topics,

        top_words=args.top_words,

        max_topic_documents=args.max_topic_documents,

        output_dir=args.output_dir
    )

    coordinator.run(args.csv)


if __name__ == "__main__":
    main()
