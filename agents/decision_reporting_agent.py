
import pandas as pd


class DecisionReportingAgent:
    """Agent 4: Evidence checking and recommendation generation."""

    def __init__(
        self,
        confidence_threshold=0.55,
        min_topic_support=10
    ):
        self.confidence_threshold = confidence_threshold
        self.min_topic_support = min_topic_support

    def run(self, sentiment_result, topic_result):

        sentiment_df = sentiment_result["data"].copy()
        topic_df = topic_result["data"].copy()

        topics_metadata = topic_result["summary"]["topics"]

        # Validate inputs
        required_sentiment = [
            "Predicted_Sentiment",
            "Prediction_Confidence"
        ]

        required_topic = [
            "Topic_ID",
            "Predicted_Sentiment"
        ]

        if not all(
            col in sentiment_df.columns
            for col in required_sentiment
        ):
            raise ValueError("Missing sentiment fields.")

        if not all(
            col in topic_df.columns
            for col in required_topic
        ):
            raise ValueError("Missing topic fields.")

        # Overall sentiment distribution
        overall_distribution = (
            sentiment_df["Predicted_Sentiment"]
            .value_counts()
            .to_dict()
        )

        # Identify low-confidence predictions
        low_confidence_df = sentiment_df[
            sentiment_df["Prediction_Confidence"]
            < self.confidence_threshold
        ]

        # Topic metadata lookup
        topic_map = {
            item["topic_id"]: item
            for item in topics_metadata
        }

        topic_reports = []
        recommendations = []
        flagged_topics = []

        # Analyse discovered topics
        for topic_id, group in topic_df.groupby("Topic_ID"):

            # Ignore comments not assigned to a topic
            if topic_id == 0:
                continue

            total = len(group)

            distribution = (
                group["Predicted_Sentiment"]
                .value_counts()
                .to_dict()
            )

            positive_count = distribution.get("Positive", 0)
            negative_count = distribution.get("Negative", 0)

            positive_share = positive_count / total
            negative_share = negative_count / total

            average_confidence = float(
                group["Prediction_Confidence"].mean()
            )

            metadata = topic_map.get(int(topic_id), {})

            keywords = metadata.get("keywords", [])

            representatives = metadata.get(
                "representative_comments", []
            )

            # Decision-making rules
            if total < self.min_topic_support:
                decision = "insufficient_evidence"
                recommendation = (
                    "Collect more comments before making "
                    "decisions about this topic."
                )
                flagged_topics.append(int(topic_id))

            elif average_confidence < self.confidence_threshold:
                decision = "requires_review"
                recommendation = (
                    "Review this topic because sentiment "
                    "prediction confidence is low."
                )
                flagged_topics.append(int(topic_id))

            elif negative_share >= 0.50:
                decision = "negative_feedback"
                recommendation = (
                    "Investigate potential issues associated "
                    "with this topic using the supporting comments."
                )

            elif positive_share >= 0.50:
                decision = "positive_feedback"
                recommendation = (
                    "Identify the aspects receiving positive "
                    "feedback and consider maintaining them."
                )

            else:
                decision = "mixed_feedback"
                recommendation = (
                    "Monitor this topic because audience "
                    "feedback contains mixed sentiment."
                )

            topic_reports.append({
                "topic_id": int(topic_id),
                "keywords": keywords,
                "comment_count": int(total),
                "sentiment_distribution": distribution,
                "positive_share": round(positive_share, 4),
                "negative_share": round(negative_share, 4),
                "average_confidence": round(
                    average_confidence, 4
                ),
                "decision": decision,
                "recommendation": recommendation,
                "representative_comments": representatives
            })

            recommendations.append({
                "topic_id": int(topic_id),
                "decision": decision,
                "recommendation": recommendation
            })

        # Overall reporting summary
        summary = {
            "total_comments_analysed": len(sentiment_df),
            "comments_assigned_to_topics": int(
                (topic_df["Topic_ID"] != 0).sum()
            ),
            "overall_sentiment_distribution": overall_distribution,
            "low_confidence_predictions": len(low_confidence_df),
            "low_confidence_percentage": round(
                len(low_confidence_df) / len(sentiment_df) * 100,
                2
            ),
            "topics_discovered": len(topic_reports),
            "topics_flagged_for_review": len(flagged_topics)
        }

        return {
            "agent": "DecisionReportingAgent",
            "status": "success",
            "summary": summary,
            "topics": topic_reports,
            "recommendations": recommendations,
            "flagged_topics": flagged_topics,
            "low_confidence_examples": (
                low_confidence_df.head(10).to_dict("records")
            ),
            "limitations": [
                "Some comments did not contain usable TF-IDF features.",
                "Topic coherence requires manual assessment.",
                "Sentiment confidence scores are not necessarily calibrated.",
                "Recommendations are generated using predefined decision rules."
            ]
        }
