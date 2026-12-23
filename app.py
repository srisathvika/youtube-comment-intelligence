import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from langgraph_coordinator import LangGraphYouTubeCommentCoordinator


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="YouTube Comment Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 YouTube Comment Intelligence")
st.caption(
    "Multi-agent AI system for YouTube comment sentiment, "
    "topic discovery and audience insights."
)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def load_json_file(file_path):
    """Load a JSON file safely."""
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def show_sentiment_chart(df):
    """Display the predicted sentiment distribution."""
    if "Predicted_Sentiment" not in df.columns:
        st.info("Sentiment results are not available.")
        return

    counts = (
        df["Predicted_Sentiment"]
        .value_counts()
        .rename_axis("Sentiment")
        .to_frame("Comments")
    )

    st.bar_chart(counts)


def show_topic_information(topic_data):
    """Display topic information from the report."""
    if isinstance(topic_data, dict):
        topic_data = topic_data.get("topics", [])

    if not isinstance(topic_data, list) or not topic_data:
        st.info("No topic information is available in the report.")
        return

    for topic in topic_data:
        if not isinstance(topic, dict):
            continue

        topic_id = topic.get("topic_id", topic.get("Topic_ID", "Unknown"))
        keywords = topic.get("keywords", [])
        comment_count = topic.get("comment_count", 0)
        representatives = topic.get("representative_comments", [])

        with st.expander(f"Topic {topic_id} — {comment_count:,} comments"):
            st.write("**Keywords:**", ", ".join(map(str, keywords)))

            sentiment_distribution = topic.get("sentiment_distribution")
            if sentiment_distribution:
                st.write("**Sentiment distribution:**")
                st.json(sentiment_distribution)

            if representatives:
                st.write("**Representative comments:**")
                for item in representatives:
                    if isinstance(item, dict):
                        comment = item.get(
                            "CommentText",
                            item.get("comment", "")
                        )
                    else:
                        comment = str(item)

                    if comment:
                        st.write(f"- {comment}")


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("Upload your data")

uploaded_file = st.sidebar.file_uploader(
    "Upload YouTube comments CSV",
    type=["csv"],
    help=(
        "Your CSV should contain a comment-text column, "
        "such as CommentText, comment, text or cleaned_comment."
    )
)

# Clear dashboard results when the uploaded CSV is removed
if uploaded_file is None:
    keys_to_clear = [
        "results_df",
        "topic_df",
        "report",
        "metadata",
        "run_dir",
        "execution_time",
        "dashboard_section"
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)

st.sidebar.markdown("---")
st.sidebar.write("**AI Agents**")
st.sidebar.write("1. Data Collection & Preprocessing")
st.sidebar.write("2. Sentiment Analysis")
st.sidebar.write("3. Topic & Trend Analysis")
st.sidebar.write("4. Decision & Reporting")


# --------------------------------------------------
# Run pipeline
# --------------------------------------------------

if uploaded_file is None:
    st.info("Upload a CSV file from the sidebar to begin the analysis.")

    st.markdown("### System workflow")
    st.write(
        "The uploaded comments are passed through four coordinated "
        "agents to generate sentiment predictions, discover topics "
        "and produce audience insights."
    )

else:
    st.success(f"Uploaded file: {uploaded_file.name}")

    if st.button("🚀 Run AI Analysis", type="primary"):

        run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        run_dir = (
            PROJECT_ROOT
            / "outputs"
            / "streamlit_runs"
            / f"run_{run_timestamp}"
        )

        run_dir.mkdir(parents=True, exist_ok=True)

        # Save uploaded file so the coordinator receives a file path.
        input_path = run_dir / "uploaded_comments.csv"
        input_path.write_bytes(uploaded_file.getvalue())

        start_time = time.perf_counter()

        try:
            with st.spinner(
                "Running the four-agent AI pipeline. Please wait..."
            ):
                coordinator = LangGraphYouTubeCommentCoordinator(
                    output_dir=str(run_dir)
                )

                # Run the existing central coordinator.
                coordinator.run(str(input_path))

            execution_time = time.perf_counter() - start_time

            # Load generated pipeline outputs.
            results_path = run_dir / "pipeline_results.csv"
            topics_path = run_dir / "topic_analysis.csv"
            report_path = run_dir / "audience_insights_report.json"
            metadata_path = run_dir / "pipeline_metadata.json"

            if not results_path.exists():
                raise FileNotFoundError(
                    "The coordinator completed, but "
                    "pipeline_results.csv was not found."
                )

            results_df = pd.read_csv(results_path)

            topic_df = (
                pd.read_csv(topics_path)
                if topics_path.exists()
                else pd.DataFrame()
            )

            report = load_json_file(report_path)
            metadata = load_json_file(metadata_path)

            # Keep results in session state for display and downloads.
            st.session_state["results_df"] = results_df
            st.session_state["topic_df"] = topic_df
            st.session_state["report"] = report
            st.session_state["metadata"] = metadata
            st.session_state["run_dir"] = str(run_dir)
            st.session_state["execution_time"] = execution_time

            st.success("AI analysis completed successfully!")

        except Exception as exc:
            st.error("The analysis could not be completed.")
            st.exception(exc)


# --------------------------------------------------
# Dashboard results
# --------------------------------------------------

if "results_df" in st.session_state:

    results_df = st.session_state["results_df"]
    topic_df = st.session_state["topic_df"]
    report = st.session_state["report"]
    metadata = st.session_state["metadata"]
    execution_time = st.session_state["execution_time"]
    run_dir = Path(st.session_state["run_dir"])

    st.markdown("---")
    st.header("Audience Analysis Dashboard")

    # Overall metrics
    total_comments = len(results_df)

    low_confidence_count = (
        int(results_df["Needs_Review"].sum())
        if "Needs_Review" in results_df.columns
        else 0
    )

    avg_confidence = (
        float(results_df["Prediction_Confidence"].mean())
        if "Prediction_Confidence" in results_df.columns
        else 0
    )

    topic_count = (
        int(
            results_df.loc[
                results_df["Topic_ID"] != 0,
                "Topic_ID"
            ].dropna().nunique()
        )
        if "Topic_ID" in results_df.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Comments", f"{total_comments:,}")
    col2.metric("Topics Discovered", topic_count)
    col3.metric("Low Confidence", f"{low_confidence_count:,}")
    col4.metric("Average Confidence", f"{avg_confidence:.1%}")

    st.caption(f"Pipeline execution time: {execution_time:.2f} seconds")

    # Tabs
    selected_section = st.radio("Dashboard Sections",
            [
                "📈 Sentiment Overview",
                "🔍 Topic Analysis",
                "💬 Comment Explorer",
                "📋 Audience Insights"
            ],
            horizontal=True,
            key="dashboard_section",
            label_visibility="collapsed"
        )

    # --------------------------------------------------
    # Sentiment overview
    # --------------------------------------------------

    if selected_section == "📈 Sentiment Overview":
        st.subheader("Predicted Sentiment Distribution")

        show_sentiment_chart(results_df)

        if "Prediction_Confidence" in results_df.columns:
            st.subheader("Prediction Confidence")

            st.write(
                "Comments with lower prediction confidence may need "
                "additional human review."
            )

            confidence_df = results_df[
                ["Prediction_Confidence"]
            ].copy()

            st.bar_chart(
                confidence_df["Prediction_Confidence"].value_counts(
                    bins=10
                ).sort_index()
            )

        # Optional evaluation if ground-truth labels are available.
        if (
            "Sentiment" in results_df.columns
            and "Predicted_Sentiment" in results_df.columns
        ):
            from sklearn.metrics import (
                accuracy_score,
                classification_report,
                confusion_matrix
            )

            labelled = results_df.dropna(
                subset=["Sentiment", "Predicted_Sentiment"]
            )

            if not labelled.empty:
                y_true = labelled["Sentiment"].astype(str)
                y_pred = labelled["Predicted_Sentiment"].astype(str)

                accuracy = accuracy_score(y_true, y_pred)

                st.markdown("---")
                st.subheader("Model Evaluation")

                st.metric("Accuracy", f"{accuracy:.2%}")

                report_dict = classification_report(
                    y_true,
                    y_pred,
                    output_dict=True,
                    zero_division=0
                )

                st.write("**Classification report**")
                st.dataframe(
                    pd.DataFrame(report_dict).transpose(),
                    use_container_width=True
                )

                st.write("**Confusion matrix**")

                labels = sorted(set(y_true) | set(y_pred))

                cm = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=labels
                )

                st.dataframe(
                    pd.DataFrame(
                        cm,
                        index=labels,
                        columns=labels
                    ),
                    use_container_width=True
                )

    # --------------------------------------------------
    # Topic analysis
    # --------------------------------------------------

    if selected_section == "🔍 Topic Analysis":
        st.subheader("Discovered Audience Topics")

        topics = report.get("topics", [])

        if topics:
            show_topic_information(topics)

        elif not topic_df.empty:
            st.write("Topic analysis output")
            st.dataframe(topic_df, use_container_width=True)

        else:
            st.info("No topic results are available.")

        if "Topic_ID" in results_df.columns:
            st.subheader("Comments per Topic")

            topic_counts = (
                results_df.loc[
                    results_df["Topic_ID"] != 0,
                    "Topic_ID"
                ]
                .dropna()
                .value_counts()
                .sort_index()
            )

            if not topic_counts.empty:
                st.bar_chart(topic_counts)

    # --------------------------------------------------
    # Comment explorer
    # --------------------------------------------------

    if selected_section == "💬 Comment Explorer":
        st.subheader("Explore Analysed Comments")

        display_columns = [
            column
            for column in [
                "comment_id",
                "CommentText",
                "Predicted_Sentiment",
                "Prediction_Confidence",
                "Needs_Review",
                "Topic_ID"
            ]
            if column in results_df.columns
        ]

        if display_columns:
            display_df = results_df[display_columns].copy()

            sentiment_options = ["All"] + sorted(
                display_df["Predicted_Sentiment"]
                .dropna()
                .unique()
                .tolist()
            ) if "Predicted_Sentiment" in display_df.columns else ["All"]

            selected_sentiment = st.selectbox(
                "Filter by sentiment",
                sentiment_options
            )

            if selected_sentiment != "All":
                display_df = display_df[
                    display_df["Predicted_Sentiment"]
                    == selected_sentiment
                ]

            if "Needs_Review" in display_df.columns:
                review_filter = st.checkbox(
                    "Show only comments needing review"
                )

                if review_filter:
                    display_df = display_df[
                        display_df["Needs_Review"] == True
                    ]

            st.dataframe(
                display_df,
                use_container_width=True,
                height=450
            )

            st.caption(
                f"Showing {len(display_df):,} comments."
            )

    # --------------------------------------------------
    # Audience insights and recommendations
    # --------------------------------------------------

    if selected_section == "📋 Audience Insights":
        st.subheader("Decision & Reporting Agent")

        summary = report.get("summary", {})

        if summary:
            st.write("**Overall analysis summary**")
            st.json(summary)

        recommendations = report.get("recommendations", [])

        st.write("### Recommendations")

        if recommendations:
            if isinstance(recommendations, list):
                for recommendation in recommendations:
                    if isinstance(recommendation, dict):
                        st.write(
                            recommendation.get(
                                "recommendation",
                                recommendation
                            )
                        )
                    else:
                        st.write(f"- {recommendation}")
            else:
                st.write(recommendations)
        else:
            st.info(
                "No separate recommendations were found in the report."
            )

        limitations = report.get("limitations", [])

        if limitations:
            st.write("### Limitations")
            st.write(limitations)

        low_confidence_examples = report.get(
            "low_confidence_examples",
            []
        )

        if low_confidence_examples:
            st.write("### Comments Requiring Review")
            st.dataframe(
                pd.DataFrame(low_confidence_examples),
                use_container_width=True
            )

    # --------------------------------------------------
    # Downloads
    # --------------------------------------------------

    st.markdown("---")
    st.subheader("Download Analysis Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.download_button(
            "Download analysed comments",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="pipeline_results.csv",
            mime="text/csv"
        )

    with col2:
        if not topic_df.empty:
            st.download_button(
                "Download topic analysis",
                data=topic_df.to_csv(index=False).encode("utf-8"),
                file_name="topic_analysis.csv",
                mime="text/csv"
            )

    with col3:
        report_bytes = json.dumps(
            report,
            indent=4,
            default=str
        ).encode("utf-8")

        st.download_button(
            "Download insights report",
            data=report_bytes,
            file_name="audience_insights_report.json",
            mime="application/json"
        )