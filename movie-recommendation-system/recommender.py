"""
Movie Recommendation System - core recommendation logic.

Implements item-based collaborative filtering using cosine similarity
over a user-item ratings matrix, built with Pandas and Scikit-Learn.
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    def __init__(self, movies_path="data/movies.csv", ratings_path="data/ratings.csv"):
        self.movies = pd.read_csv(movies_path)
        self.ratings = pd.read_csv(ratings_path)
        self._build_matrix()

    def _build_matrix(self):
        """Build the user-item matrix and the item-item similarity matrix."""
        # Rows = movies, columns = users, values = ratings (0 where unrated)
        self.user_item = self.ratings.pivot_table(
            index="movieId", columns="userId", values="rating"
        ).fillna(0)

        # Item-item cosine similarity
        similarity = cosine_similarity(self.user_item)
        self.similarity = pd.DataFrame(
            similarity,
            index=self.user_item.index,
            columns=self.user_item.index,
        )

        # Quick lookup: movieId -> title
        self.title_by_id = dict(zip(self.movies.movieId, self.movies.title))
        self.id_by_title = {t.lower(): i for i, t in self.title_by_id.items()}

    def recommend(self, title, n=5):
        """Return the top-n movies most similar to the given title."""
        key = title.strip().lower()
        if key not in self.id_by_title:
            matches = [t for t in self.id_by_title if key in t]
            if not matches:
                return []
            key = matches[0]

        movie_id = self.id_by_title[key]
        if movie_id not in self.similarity.index:
            return []

        scores = self.similarity[movie_id].sort_values(ascending=False)
        scores = scores.drop(movie_id, errors="ignore")

        results = []
        for mid, score in scores.head(n).items():
            results.append({
                "title": self.title_by_id.get(mid, "Unknown"),
                "score": round(float(score), 3),
            })
        return results

    def all_titles(self):
        return sorted(self.title_by_id.values())


if __name__ == "__main__":
    rec = MovieRecommender()
    for movie in rec.recommend("Toy Story (1995)"):
        print(f"{movie['title']:<40} {movie['score']}")
