# CineMatch - Movie Recommendation System

A machine learning project that recommends movies using two distinct approaches: Content-Based Filtering and Collaborative Filtering (SVD).

Built as a capstone project for Fundamentals of AI and ML.

---

## Problem Statement

With thousands of movies available across OTT platforms, users often suffer from choice overload, spending more time browsing than watching. This project builds an intelligent recommendation system that suggests movies tailored to a user's taste, demonstrating core ML concepts in a real-world context.

---

## ML Concepts Used

| Concept | Applied As |
|---|---|
| TF-IDF Vectorization | Converting movie genres to feature vectors |
| Cosine Similarity | Measuring similarity between movies |
| Matrix Factorization | Building latent user/movie factor models |
| SVD (Singular Value Decomposition) | Decomposing the user-rating matrix |
| RMSE | Evaluating collaborative filter accuracy |

---

## Project Structure

```
movie-recommender/
|
|-- app.py                  # Streamlit web application (main UI)
|-- notebook.ipynb          # Jupyter notebook (EDA + full walkthrough)
|-- requirements.txt        # Python dependencies
|-- PROJECT_REPORT.md       # Project report
|-- README.md               # This file
```

---

## Setup and Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Step 1: Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/movie-recommender.git
cd movie-recommender
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit app
```bash
streamlit run app.py
```

The app will open at http://localhost:8501 in your browser.

### (Optional) Run the Jupyter Notebook
```bash
jupyter notebook notebook.ipynb
```

---

## How to Use

### Web App

1. Choose a method from the sidebar:
   - Content-Based Filtering: pick a movie you like, get similar ones
   - Collaborative Filtering: pick a user ID, get personalized picks
   - Compare Both: see both methods side-by-side with a comparison table

2. Select your input (movie title or user ID)

3. Click the Recommend button -- results appear as cards with genre tags and scores

4. Adjust the number of recommendations using the slider (3-10)

---

## How It Works

### Method 1: Content-Based Filtering

```
Movie Genres -> TF-IDF Vectors -> Cosine Similarity Matrix -> Top-N Similar Movies
```

- Each movie's genres are converted to a numerical vector using TF-IDF
- Cosine similarity is computed between all movie pairs
- Movies most similar to your chosen movie are returned

### Method 2: Collaborative Filtering (SVD)

```
User-Movie Rating Matrix -> Mean Centering -> SVD Decomposition -> Predicted Ratings -> Top-N Unseen Movies
```

- A User x Movie matrix is built from ratings
- SVD decomposes this into latent user and movie factors
- Missing ratings are predicted; top unseen movies are recommended

---

## Evaluation

The collaborative filter is evaluated using RMSE (Root Mean Squared Error) on known ratings. The notebook includes:
- Actual vs Predicted rating scatter plot
- Genre distribution charts
- Cosine similarity heatmap

---

## Dataset

This project uses a built-in sample dataset of 50 popular movies and 10 users for demonstration.

To use the full MovieLens dataset:
1. Download from: https://grouplens.org/datasets/movielens/latest/
2. Replace the data loading section in app.py and notebook.ipynb with:

```python
movies_df = pd.read_csv('ml-latest-small/movies.csv')
ratings_df = pd.read_csv('ml-latest-small/ratings.csv')
```

---

## References

- MovieLens Dataset -- GroupLens Research, University of Minnesota
- Scikit-learn Documentation -- https://scikit-learn.org
- Streamlit Documentation -- https://docs.streamlit.io
- Koren, Y. et al. (2009). Matrix Factorization Techniques for Recommender Systems. IEEE Computer.

---

## Author

**Ashish Kumar Rai**
Registration Number: 24BAI10666
VIT -- Fundamentals of AI and ML

---

## License

MIT License -- free to use and modify.
