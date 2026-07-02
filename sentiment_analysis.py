import string
import pandas as pd
from textblob import TextBlob
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


#Lload the dataset

DATA_PATH = "amazon_reviews.csv"

df = pd.read_csv(DATA_PATH)

# Keep only the review text column and drop empty reviews
df = df[["reviewText"]].dropna().reset_index(drop=True)
df.rename(columns={"reviewText": "review"}, inplace=True)

print(f"Loaded {len(df)} reviews.\n")



#text cleaning function

def clean_text(text: str) -> str:

    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join(ch for ch in text if not ch.isdigit()) #remove digits

    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS] #remove stop words

    return " ".join(words)


df["clean_review"] = df["review"].apply(clean_text)



#sentiment scoring with TextBlob
def get_sentiment_score(text: str) -> float:
    """Returns the polarity score of a text: -1 (very negative) to +1 (very positive)."""
    return TextBlob(text).sentiment.polarity


df["sentiment_score"] = df["clean_review"].apply(get_sentiment_score)



# label each review as positive negative neutral

def label_sentiment(score: float) -> str:
    if score > 0.05:
        return "Positive"
    elif score < -0.05:
        return "Negative"
    else:
        return "Neutral"


df["sentiment_label"] = df["sentiment_score"].apply(label_sentiment)



# print statistics
print("Sample results:")
preview = df[["review", "sentiment_score", "sentiment_label"]].head(5).copy()
preview["review"] = preview["review"].str.slice(0, 70) + "..."
print(preview.to_string(index=False), "\n")

counts = df["sentiment_label"].value_counts()
percentages = df["sentiment_label"].value_counts(normalize=True) * 100

print("Sentiment distribution:")
for label in ["Positive", "Negative", "Neutral"]:
    c = counts.get(label, 0)
    p = percentages.get(label, 0)
    print(f"  {label:8s}: {c:4d} reviews  ({p:5.1f}%)")

print(f"\nAverage sentiment score: {df['sentiment_score'].mean():.3f}")

# save dataset to new CSV file
df.to_csv("amazon_reviews_with_sentiment.csv", index=False)
print("\nSaved results to amazon_reviews_with_sentiment.csv")
