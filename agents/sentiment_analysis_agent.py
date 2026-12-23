import joblib
import pandas as pd

from pathlib import Path


class SentimentAnalysisAgent:

    def __init__(self, confidence_threshold=0.55):

        # Locate project directory
        project_root = Path(__file__).resolve().parents[1]

        # Load trained model and vectorizer
        self.model = joblib.load(
            project_root / "models" /
            "logistic_regression_sentiment.joblib"
        )

        self.vectorizer = joblib.load(
            project_root / "models" /
            "tfidf_vectorizer.joblib"
        )

        self.confidence_threshold = confidence_threshold

    def run(self, comments_df):

        if "cleaned_comment" not in comments_df.columns:
            raise ValueError("Missing cleaned_comment column")

        df = comments_df.copy()

        # Transform comments using trained TF-IDF vectorizer
        X_tfidf = self.vectorizer.transform(
            df["cleaned_comment"].fillna("").astype(str)
        )

        # Predict sentiment
        predictions = self.model.predict(X_tfidf)

        # Calculate prediction probabilities
        probabilities = self.model.predict_proba(X_tfidf)

        df["Predicted_Sentiment"] = predictions

        df["Prediction_Confidence"] = probabilities.max(axis=1)

        # Store individual class probabilities
        for index, sentiment in enumerate(self.model.classes_):

            df[f"Probability_{sentiment}"] = probabilities[:, index]

        # Identify uncertain predictions
        df["Needs_Review"] = (
            df["Prediction_Confidence"] <
            self.confidence_threshold
        )

        summary = {
            "total_comments": len(df),
            "sentiment_distribution": (
                df["Predicted_Sentiment"]
                .value_counts()
                .to_dict()
            ),
            "low_confidence_comments": int(
                df["Needs_Review"].sum()
            ),
            "average_confidence": round(
                float(df["Prediction_Confidence"].mean()), 4
            )
        }

        return {
            "data": df,
            "summary": summary
        }