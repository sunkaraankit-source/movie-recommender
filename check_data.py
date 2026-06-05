import pandas as pd

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")
tags = pd.read_csv("data/tags.csv")
links = pd.read_csv("data/links.csv")

print("Movies")
print(movies.head())

print("\nRatings")
print(ratings.head())

print("\nTags")
print(tags.head())

print("\nLinks")
print(links.head())

print("\nDataset Summary")
print("Movies:", len(movies))
print("Ratings:", len(ratings))
print("Tags:", len(tags))
print("Links:", len(links))