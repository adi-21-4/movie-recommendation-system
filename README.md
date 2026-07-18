# Movie Recommendation System

A machine learning-based movie recommendation system built with Python (Pandas, Scikit-Learn). It uses **item-based collaborative filtering** with cosine similarity over a user-item ratings matrix, served through a Flask web interface.

## Features

- Item-based collaborative filtering using cosine similarity
- Recommends movies similar to a chosen title based on user rating patterns
- Interactive web UI built with Flask and HTML/CSS
- Sample MovieLens-style dataset included so it runs out of the box

## Tech Stack

- **Language:** Python
- **ML / Data:** Pandas, Scikit-Learn
- **Web:** Flask, HTML/CSS

## Project Structure

```
movie-recommendation-system/
├── app.py               # Flask web app
├── recommender.py       # Collaborative filtering logic
├── requirements.txt
├── data/
│   ├── movies.csv       # movieId, title, genres
│   └── ratings.csv      # userId, movieId, rating
└── templates/
    └── index.html       # Web interface
```

## Getting Started

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:
   ```bash
   python app.py
   ```
   Open http://127.0.0.1:5000 in your browser.

You can also test the recommender directly from the command line:
```bash
python recommender.py
```

## How It Works

1. Ratings are loaded into a user-item matrix (movies as rows, users as columns).
2. Cosine similarity is computed between every pair of movies.
3. Given a selected movie, the system returns the most similar titles by similarity score.

## Using a Larger Dataset

The included dataset is small for demonstration. To scale up, replace the files in `data/` with the [MovieLens](https://grouplens.org/datasets/movielens/) dataset (the `movies.csv` and `ratings.csv` column names already match the MovieLens format).
