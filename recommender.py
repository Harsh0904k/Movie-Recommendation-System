import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

movies = pd.read_csv("movies.csv")
movies["genres"] = movies["genres"].fillna("")

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()


def recommend(movie_title):
    if movie_title not in indices:
        return []

    idx = indices[movie_title]

    # Compute similarity only for the selected movie
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()

    # Get the top 5 most similar movies (excluding the current one)
    movie_indices = sim_scores.argsort()[-6:-1][::-1]

    recommended_movies = []
    for i in movie_indices:
        row = movies.iloc[i]
        title_with_year = row["title"]
        genres_str = row["genres"]
        
        # Extract year if present, e.g., "Toy Story (1995)" -> "1995"
        year_match = re.search(r'\((\d{4})\)', title_with_year)
        year = year_match.group(1) if year_match else ""
        
        # Clean title (remove the year parenthesis)
        clean_title = re.sub(r'\s*\(\d{4}\)', '', title_with_year).strip()
        # If title has wrapping quotes, strip them
        if (clean_title.startswith('"') and clean_title.endswith('"')) or (clean_title.startswith("'") and clean_title.endswith("'")):
            clean_title = clean_title[1:-1].strip()
            
        # Parse genres into a list
        genres_list = [g.strip() for g in genres_str.split('|') if g.strip() and g.strip().lower() != '(no genres listed)']
        
        recommended_movies.append({
            "title": clean_title,
            "year": year,
            "genres": genres_list,
            "full_title": title_with_year
        })

    return recommended_movies


def get_movie_titles():
    return sorted(movies["title"].tolist())