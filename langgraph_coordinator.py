"""
LangGraph controller for the YouTube Comment Intelligence system.

This controller reuses the four existing agents without modifying them.
It writes outputs to a separate directory by default, leaving the original
main.py pipeline and its outputs untouched.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from agents.data_collection_agent import DataCollectionAgent
from agents.sentiment_analysis_agent import SentimentAnalysisAgent
from agents.topic_analysis_agent import TopicAnalysisAgent
from agents.decision_reporting_agent import DecisionReportingAgent


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "langgraph_run"


class PipelineState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    source: Any
    collection_result: dict[str, Any]
    sentiment_result: dict[str, Any]
    topic_result: dict[str, Any]
    decision_result: dict[str, Any]
    clean_comments: pd.DataFrame
    sentiment_data: pd.DataFrame
    topic_input: pd.DataFrame
    topic_data: pd.DataFrame
    merged_results: pd.DataFrame
    unique_topic_count: int
    topic_selection_method: str
    stage_times: dict[str, float]
    error_message: str
    status: str
    metadata: dict[str, Any]
    output_paths: dict[str, str]


def _make_json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Pandas values, including dictionary keys, for JSON."""
    if isinstance(value, dict):
        safe = {}
        for key, item in value.items():
            if isinstance(key, np.generic):
                key = key.item()
            elif key is not None and not isinstance(key, (str, int, float, bool)):
                key = str(key)
            safe[key] = _make_json_safe(item)
        return safe
    if isinstance(value, (list, tuple, set)):
        return [_make_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _json_default(value: Any) -> Any:
    """Fallback conversion for objects not handled by _make_json_safe."""
    converted = _make_json_safe(value)
    if converted is value:
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    return converted


class LangGraphYouTubeCommentCoordinator:
    """
    Coordinate the four existing YouTube comment agents using LangGraph.

    The defaults match the established main.py configuration:
    confidence_threshold=0.55, min_topic_support=10, num_topics=3,
    top_words=5, and no default cap on topic documents.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.55,
        min_topic_support: int = 10,
        num_topics: int = 3,
        top_words: int = 5,
        max_topic_documents: int | None = None,
        random_state: int = 42,
        output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    ) -> None:
        if not 0 < confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        if min_topic_support < 1:
            raise ValueError("Minimum topic support must be at least 1.")
        if num_topics < 1:
            raise ValueError("Number of topics must be at least 1.")
        if top_words < 1:
            raise ValueError("Number of topic keywords must be at least 1.")
        if max_topic_documents is not None and max_topic_documents < 3:
            raise ValueError("Topic document limit must be at least 3.")

        self.confidence_threshold = confidence_threshold
        self.min_topic_support = min_topic_support
        self.num_topics = num_topics
        self.top_words = top_words
        self.max_topic_documents = max_topic_documents
        self.random_state = random_state

        self.agent1 = DataCollectionAgent()
        self.agent2 = SentimentAnalysisAgent(
            confidence_threshold=confidence_threshold
        )
        self.agent3 = TopicAnalysisAgent(
            num_topics=num_topics,
            top_words=top_words,
        )
        self.agent4 = DecisionReportingAgent(
            confidence_threshold=confidence_threshold,
            min_topic_support=min_topic_support,
        )

        self.output_dir = Path(output_dir)
        if not self.output_dir.is_absolute():
            self.output_dir = PROJECT_ROOT / self.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.graph = self._build_graph()

    def _build_graph(self):
        """Create the LangGraph state graph and its conditional transitions."""
        workflow = StateGraph(PipelineState)

        workflow.add_node("agent_1_data_collection", self._run_agent_1)
        workflow.add_node("agent_2_sentiment", self._run_agent_2)
        workflow.add_node("prepare_topic_input", self._prepare_topic_input)
        workflow.add_node("agent_3_topic_analysis", self._run_agent_3)
        workflow.add_node("agent_4_decision_reporting", self._run_agent_4)
        workflow.add_node("save_outputs", self._save_outputs)
        workflow.add_node("handle_failure", self._handle_failure)

        workflow.add_edge(START, "agent_1_data_collection")

        workflow.add_conditional_edges(
            "agent_1_data_collection",
            self._route_on_error,
            {"continue": "agent_2_sentiment", "failure": "handle_failure"},
        )
        workflow.add_conditional_edges(
            "agent_2_sentiment",
            self._route_on_error,
            {"continue": "prepare_topic_input", "failure": "handle_failure"},
        )
        workflow.add_conditional_edges(
            "prepare_topic_input",
            self._route_topic_input,
            {"continue": "agent_3_topic_analysis", "failure": "handle_failure"},
        )
        workflow.add_conditional_edges(
            "agent_3_topic_analysis",
            self._route_on_error,
            {"continue": "agent_4_decision_reporting", "failure": "handle_failure"},
        )
        workflow.add_conditional_edges(
            "agent_4_decision_reporting",
            self._route_on_error,
            {"continue": "save_outputs", "failure": "handle_failure"},
        )

        workflow.add_edge("save_outputs", END)
        workflow.add_edge("handle_failure", END)

        return workflow.compile()

    @staticmethod
    def _route_on_error(state: PipelineState) -> str:
        return "failure" if state.get("error_message") else "continue"

    @staticmethod
    def _route_topic_input(state: PipelineState) -> str:
        if state.get("error_message"):
            return "failure"
        return "continue" if state.get("unique_topic_count", 0) >= 3 else "failure"

    @staticmethod
    def _with_stage_time(
        state: PipelineState, stage_name: str, started: float
    ) -> dict[str, float]:
        times = dict(state.get("stage_times", {}))
        times[stage_name] = round(time.perf_counter() - started, 4)
        return times

    def _run_agent_1(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = self.agent1.run(state["source"])
            comments = result["data"]
            if comments is None or comments.empty:
                raise ValueError("Agent 1 returned no valid comments.")

            print("[LangGraph] Agent 1 completed:", result.get("summary", {}))
            return {
                "collection_result": result,
                "clean_comments": comments,
                "stage_times": self._with_stage_time(
                    state, "agent_1_seconds", started
                ),
            }
        except Exception as exc:
            return {
                "error_message": f"Agent 1 (data collection) failed: {exc}",
                "stage_times": self._with_stage_time(
                    state, "agent_1_seconds", started
                ),
            }

    def _run_agent_2(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = self.agent2.run(state["clean_comments"])
            predictions = result["data"]
            if predictions is None or predictions.empty:
                raise ValueError("Agent 2 returned no sentiment predictions.")

            print("[LangGraph] Agent 2 completed:", result.get("summary", {}))
            return {
                "sentiment_result": result,
                "sentiment_data": predictions,
                "stage_times": self._with_stage_time(
                    state, "agent_2_seconds", started
                ),
            }
        except Exception as exc:
            return {
                "error_message": f"Agent 2 (sentiment analysis) failed: {exc}",
                "stage_times": self._with_stage_time(
                    state, "agent_2_seconds", started
                ),
            }

    def _prepare_topic_input(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            # Follow main.py: topic modelling uses unique, non-empty cleaned text.
            candidates = state["sentiment_data"].copy()
            candidates["cleaned_comment"] = (
                candidates["cleaned_comment"]
                .fillna("")
                .astype(str)
                .str.strip()
            )
            candidates = candidates[
                candidates["cleaned_comment"].ne("")
            ].drop_duplicates(
                subset=["cleaned_comment"],
                keep="first",
            )

            # Ground-truth labels must not be exposed to topic discovery.
            candidates = candidates.drop(columns=["Sentiment"], errors="ignore")

            unique_count = len(candidates)
            if unique_count < 3:
                raise ValueError(
                    "At least three unique, non-empty comments are required "
                    f"for topic modelling; found {unique_count}."
                )

            if (
                self.max_topic_documents is not None
                and unique_count > self.max_topic_documents
            ):
                topic_input = candidates.sample(
                    n=self.max_topic_documents,
                    random_state=self.random_state,
                ).reset_index(drop=True)
                selection_method = "random_sample"
            else:
                topic_input = candidates.reset_index(drop=True)
                selection_method = "all_unique_comments"

            return {
                "topic_input": topic_input,
                "unique_topic_count": unique_count,
                "topic_selection_method": selection_method,
                "stage_times": self._with_stage_time(
                    state, "prepare_topic_input_seconds", started
                ),
            }
        except Exception as exc:
            return {
                "error_message": f"Topic input preparation failed: {exc}",
                "stage_times": self._with_stage_time(
                    state, "prepare_topic_input_seconds", started
                ),
            }

    def _run_agent_3(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = self.agent3.run(state["topic_input"])
            topic_data = result["data"]
            topic_summary = result.get("summary", {})

            if topic_data is None or topic_data.empty:
                raise ValueError("Agent 3 returned no topic records.")
            if not topic_summary.get("topics"):
                raise ValueError("Agent 3 did not discover any usable topics.")

            print(
                "[LangGraph] Agent 3 completed:",
                {
                    "unique_comments_input": state["unique_topic_count"],
                    "topics_discovered": topic_summary.get("number_of_topics"),
                },
            )
            return {
                "topic_result": result,
                "topic_data": topic_data,
                "stage_times": self._with_stage_time(
                    state, "agent_3_seconds", started
                ),
            }
        except Exception as exc:
            return {
                "error_message": f"Agent 3 (topic analysis) failed: {exc}",
                "stage_times": self._with_stage_time(
                    state, "agent_3_seconds", started
                ),
            }

    def _run_agent_4(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = self.agent4.run(
                state["sentiment_result"],
                state["topic_result"],
            )
            print("[LangGraph] Agent 4 completed:", result.get("summary", {}))
            return {
                "decision_result": result,
                "stage_times": self._with_stage_time(
                    state, "agent_4_seconds", started
                ),
            }
        except Exception as exc:
            return {
                "error_message": f"Agent 4 (decision and reporting) failed: {exc}",
                "stage_times": self._with_stage_time(
                    state, "agent_4_seconds", started
                ),
            }

    def _save_outputs(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            sentiment_data = state["sentiment_data"].copy()
            topic_data = state["topic_data"].copy()

            # Map topic assignments onto all sentiment-predicted records.
            assignment_columns = [
                col for col in ["cleaned_comment", "Topic_ID", "Topic_Score"]
                if col in topic_data.columns
            ]
            if "cleaned_comment" not in assignment_columns or "Topic_ID" not in assignment_columns:
                raise ValueError(
                    "Agent 3 output must contain cleaned_comment and Topic_ID."
                )

            assignments = topic_data[assignment_columns].drop_duplicates(
                subset=["cleaned_comment"],
                keep="first",
            )

            merged = sentiment_data.merge(
                assignments,
                on="cleaned_comment",
                how="left",
                validate="many_to_one",
            )

            merged["Topic_ID"] = (
                pd.to_numeric(merged["Topic_ID"], errors="coerce")
                .fillna(0)
                .astype(int)
            )

            pipeline_path = self.output_dir / "pipeline_results.csv"
            topic_path = self.output_dir / "topic_analysis.csv"
            report_path = self.output_dir / "audience_insights_report.json"
            metadata_path = self.output_dir / "pipeline_metadata.json"

            merged.to_csv(pipeline_path, index=False)
            topic_data.to_csv(topic_path, index=False)

            decision_result = state["decision_result"]
            with report_path.open("w", encoding="utf-8") as handle:
                json.dump(
                    _make_json_safe(decision_result),
                    handle,
                    indent=4,
                    ensure_ascii=False,
                    default=_json_default,
                )

            stage_times = self._with_stage_time(
                state, "save_outputs_seconds", started
            )
            total_stage_time = round(sum(stage_times.values()), 4)

            metadata = {
                "orchestrator": "LangGraph StateGraph",
                "status": "success",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "input_rows": int(
                    state["collection_result"]["summary"].get("input_rows", 0)
                ),
                "valid_comments": int(len(state["clean_comments"])),
                "sentiment_predictions": int(len(sentiment_data)),
                "unique_topic_candidates": int(state["unique_topic_count"]),
                "topic_documents_used": int(len(state["topic_input"])),
                "topic_selection_method": state["topic_selection_method"],
                "comments_assigned_to_topics": int(
                    (merged["Topic_ID"] != 0).sum()
                ),
                "topics_discovered": int(
                    state["topic_result"]["summary"].get("number_of_topics", 0)
                ),
                "confidence_threshold": self.confidence_threshold,
                "minimum_topic_support": self.min_topic_support,
                "stage_times_seconds": stage_times,
                "sum_of_stage_times_seconds": total_stage_time,
                "agent_1_summary": state["collection_result"].get("summary", {}),
                "agent_2_summary": state["sentiment_result"].get("summary", {}),
                "agent_3_summary": state["topic_result"].get("summary", {}),
                "agent_4_summary": decision_result.get("summary", {}),
                "output_files": {
                    "pipeline_results": str(pipeline_path),
                    "topic_analysis": str(topic_path),
                    "audience_insights_report": str(report_path),
                    "pipeline_metadata": str(metadata_path),
                },
            }

            with metadata_path.open("w", encoding="utf-8") as handle:
                json.dump(
                    _make_json_safe(metadata),
                    handle,
                    indent=4,
                    ensure_ascii=False,
                    default=_json_default,
                )

            return {
                "merged_results": merged,
                "metadata": metadata,
                "output_paths": {
                    "pipeline_results": str(pipeline_path),
                    "topic_analysis": str(topic_path),
                    "audience_insights_report": str(report_path),
                    "pipeline_metadata": str(metadata_path),
                },
                "stage_times": stage_times,
                "status": "success",
            }
        except Exception as exc:
            return {"error_message": f"Saving pipeline outputs failed: {exc}"}

    @staticmethod
    def _handle_failure(state: PipelineState) -> dict[str, Any]:
        message = state.get("error_message", "The LangGraph workflow failed.")
        print("[LangGraph] Workflow stopped:", message)
        return {"status": "failed", "error_message": message}

    def run(self, source: Any) -> dict[str, Any]:
        """Run the graph and return results plus paths to the generated files."""
        started = time.perf_counter()
        final_state = self.graph.invoke({"source": source})

        if final_state.get("status") != "success":
            raise RuntimeError(
                final_state.get("error_message", "LangGraph workflow failed.")
            )

        total_seconds = round(time.perf_counter() - started, 4)
        metadata = dict(final_state.get("metadata", {}))
        metadata["total_execution_seconds"] = total_seconds

        metadata_path = Path(
            final_state["output_paths"]["pipeline_metadata"]
        )
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(
                _make_json_safe(metadata),
                handle,
                indent=4,
                ensure_ascii=False,
                default=_json_default,
            )

        return {
            "status": "success",
            "results": final_state["merged_results"],
            "agent_1": final_state["collection_result"],
            "agent_2": final_state["sentiment_result"],
            "agent_3": final_state["topic_result"],
            "agent_4": final_state["decision_result"],
            "metadata": metadata,
            "output_paths": final_state["output_paths"],
            "execution_time_seconds": total_seconds,
            "output_dir": str(self.output_dir),
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the YouTube Comment Intelligence pipeline with LangGraph."
    )
    parser.add_argument("csv_path", help="Path to the input comments CSV.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory (default: outputs/langgraph_run).",
    )
    parser.add_argument("--num-topics", type=int, default=3)
    parser.add_argument("--top-words", type=int, default=5)
    parser.add_argument("--confidence-threshold", type=float, default=0.55)
    parser.add_argument("--min-topic-support", type=int, default=10)
    parser.add_argument(
        "--max-topic-documents",
        type=int,
        default=None,
        help="Optional topic modelling limit; default uses all unique usable comments.",
    )
    args = parser.parse_args()

    coordinator = LangGraphYouTubeCommentCoordinator(
        num_topics=args.num_topics,
        top_words=args.top_words,
        confidence_threshold=args.confidence_threshold,
        min_topic_support=args.min_topic_support,
        max_topic_documents=args.max_topic_documents,
        output_dir=args.output_dir,
    )
    run_result = coordinator.run(args.csv_path)

    print("\nLangGraph pipeline completed successfully.")
    print("Total comments:", len(run_result["results"]))
    print("Execution time:", run_result["execution_time_seconds"], "seconds")
    print("Output directory:", run_result["output_dir"])
    print("Output files:")
    for name, file_path in run_result["output_paths"].items():
        print(f"  {name}: {file_path}")
