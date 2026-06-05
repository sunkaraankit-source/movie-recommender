import pandas as pd
import joblib

from surprise import Dataset
from surprise import Reader
from surprise import SVD

# Load ratings
ratings = pd.read_csv("data/ratings.csv")

# Define rating scale
reader = Reader(rating_scale=(0.5, 5))

# Convert dataframe into Surprise format
data = Dataset.load_from_df(
    ratings[['userId', 'movieId', 'rating']],
    reader
)

# Build training set
trainset = data.build_full_trainset()

# Create model
model = SVD()

print("Training model...")

# Train
model.fit(trainset)

# Save model
joblib.dump(
    model,
    "models/svd_model.pkl"
)

print("Model saved successfully!")