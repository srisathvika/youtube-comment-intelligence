
from datasets import load_dataset
import pandas as pd
from collections import Counter
import os

# Dataset details
DATASET_NAME = "Arshia82sbn/youtube-sentiment-dataset"

# Load dataset
print("Downloading dataset...")

dataset = load_dataset(DATASET_NAME, split="train")

print("\nDataset loaded successfully!")

# Basic information
print("\nNumber of records:", len(dataset))
print("\nAvailable columns:")
print(dataset.column_names)

# Display sample records
print("\nFirst 5 records:")
sample_df = dataset.select(range(5)).to_pandas()
print(sample_df[[
    "VideoTitle",
    "CommentText",
    "Sentiment",
    "Sentiment_label"
]].to_string(index=False))

# Sentiment distribution
sentiments = Counter(dataset["Sentiment"])

print("\nSentiment distribution:")
for label, count in sentiments.items():
    print(f"{label}: {count:,} ({count/len(dataset)*100:.2f}%)")

# Missing value inspection for important columns
print("\nChecking missing values...")
for column in ["CommentText", "Sentiment"]:
    values = dataset[column]
    missing = sum(
        value is None or
        (isinstance(value, str) and not value.strip())
        for value in values
    )
    print(f"{column}: {missing:,}")

# Export original dataset to CSV
output_path = "youtube-comment-intelligence/data/raw/youtube_comments_raw.csv"

os.makedirs("data/raw", exist_ok=True)

print("\nExporting dataset to CSV...")
dataset.to_csv(output_path, index=False)

print("\nDataset saved successfully!")
print("Location:", output_path)
