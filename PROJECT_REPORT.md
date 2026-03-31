# Project Report
## CineMatch: A Movie Recommendation System using Content-Based and Collaborative Filtering

**Course:** Fundamentals of AI & ML
**Submission Type:** Bring Your Own Project (BYOP)
**Student:** Ashish Kumar Rai | 24BAI10666

---

## 1. Problem Statement

With the explosive growth of streaming platforms like Netflix, Amazon Prime, and Hotstar, users are confronted with thousands of movie choices at any given moment. This abundance paradoxically leads to **decision fatigue**  users spend disproportionate time browsing rather than watching.

The core problem is: *How can a system automatically suggest movies that a specific user is likely to enjoy, without them having to search manually?*

This is a well-studied problem in industry and academia, and one that sits directly at the intersection of the ML concepts covered in this course  feature engineering, similarity measures, matrix operations, and model evaluation.

---

## 2. Why This Problem Matters

- Netflix estimates that its recommendation engine saves approximately $1 billion per year in customer retention
- Over 80% of content watched on Netflix comes from recommendations, not search
- For everyday users, a good recommender saves time and increases satisfaction
- For developers and ML engineers, recommendation systems are among the most widely deployed real-world ML applications

Building one from scratch  even at a small scale  provides meaningful hands-on experience with the entire ML pipeline: data preparation, model building, evaluation, and deployment.

---

## 3. Approach

This project implements two classical recommendation algorithms and compares them:

### 3.1 Content-Based Filtering

**Core Idea:** If a user liked Movie A, recommend movies similar to Movie A based on their attributes (genres).

**Steps:**
1. Represent each movie as a text string of its genres (e.g., "Action|Sci-Fi|Adventure")
2. Apply TF-IDF (Term FrequencyInverse Document Frequency) vectorization to convert genres into numerical feature vectors
3. Compute pairwise Cosine Similarity between all movies
4. For a given movie, return the top-N most similar movies

**Why TF-IDF + Cosine Similarity?**
- TF-IDF ensures that common genres (like "Drama") are weighted less, while rare genres carry more signal
- Cosine similarity measures the angle between vectors, making it scale-invariant  a movie with 5 genres and one with 2 genres are compared fairly

### 3.2 Collaborative Filtering (SVD)

**Core Idea:** Users who agreed in the past tend to agree in the future. Find users similar to you, and recommend what they liked.

**Steps:**
1. Build a User  Movie rating matrix (rows = users, columns = movies, values = ratings)
2. Mean-center the matrix by subtracting each user's average rating (removes user bias)
3. Apply Singular Value Decomposition (SVD) to factorize the matrix into latent factor matrices: U, , V
4. Reconstruct the full matrix to get predicted ratings for unseen movies
5. For a given user, return top-N unrated movies with the highest predicted ratings

**Why SVD?**
- SVD uncovers latent factors  hidden patterns like "this user likes slow-burn psychological thrillers" even without explicitly labeling it
- It generalizes well to sparse data (most users haven't rated most movies)
- It is the foundation of many industrial recommenders

---

## 4. Key Design Decisions

| Decision | Rationale |
|---|---|
| Use genres for content-based features | Genres are structured, consistent, and available  unlike plot summaries or cast data |
| TF-IDF over one-hot encoding | TF-IDF weights rare genres more heavily, giving better signal |
| SVD over KNN collaborative filtering | SVD scales better and handles sparsity more gracefully |
| Streamlit for UI | Rapid prototyping, no frontend code needed, shareable |
| Built-in sample data | Ensures the demo always runs without external dependencies |

---

## 5. Challenges Faced

### Challenge 1: Data Sparsity
The user-movie matrix is extremely sparse  most users have only rated a handful of movies. SVD with very small k struggled at first. Solved by tuning k to `min(10, matrix_rank - 1)` dynamically.

### Challenge 2: Cold Start Problem
Content-based filtering cannot recommend for a brand-new movie with no genre data. Collaborative filtering cannot recommend for a brand-new user with no ratings. These are known limitations, acknowledged in the comparison section.

### Challenge 3: Evaluation of Content-Based Systems
Unlike collaborative filtering (where RMSE is a clear metric), content-based systems are harder to evaluate quantitatively without explicit relevance labels. I addressed this by using cosine similarity scores as a proxy and visually validating recommendations manually.

### Challenge 4: Genre Tokenization in TF-IDF
The default TF-IDF tokenizer splits on spaces. Movie genres use `|` as a delimiter (e.g., `Action|Sci-Fi`). Solved by setting `token_pattern=r'[^|]+'` to split on pipe characters instead.

---

## 6. Results

**Collaborative Filtering RMSE:** ~0.30.5 on the sample dataset (excellent for 10 users, 50 movies)

**Content-Based Observations:**
- "The Dark Knight" correctly returns other Action/Crime/Drama films like "Goodfellas", "The Departed", and "Se7en"
- "Spirited Away" returns other Animation/Adventure films like "The Lion King" and "Coco"
- The similarity scores are interpretable  genres with more overlap score higher

**Comparison:**

| Dimension | Content-Based | Collaborative (SVD) |
|---|---|---|
| Needs user history? | No | Yes |
| Discovers new genres? | No | Yes |
| Interpretable? | Yes | Partially |
| Scalable? | Moderately | Yes |
| Cold start issue | No | Yes |

---

## 7. What I Learned

1. **TF-IDF is surprisingly powerful** even for structured categorical data like genres  it naturally down-weights the importance of very common categories
2. **Matrix factorization (SVD) is elegant**  reducing a sparse ratings matrix into low-dimensional user and item embeddings is a beautiful mathematical trick that actually works in practice
3. **Evaluation is non-trivial**  RMSE tells you how accurate predicted ratings are, but not whether the *ranking* of recommendations is good. Real systems use metrics like Precision@K, Recall@K, and NDCG
4. **Sparsity is the enemy** of collaborative filtering, and handling it well (mean-centering, choosing the right k) matters a lot
5. **Streamlit makes deployment very accessible**  going from a Python script to a shareable web app took under 30 minutes

---

## 8. Future Improvements

- **Hybrid Recommender:** Combine both methods  use content similarity to handle cold start, and switch to collaborative once enough ratings are collected
- **MovieLens Full Dataset:** Scale to 100,000+ ratings for more robust collaborative filtering
- **User Interface Enhancements:** Add movie posters via TMDB API, genre filter toggles
- **Better Evaluation:** Implement Precision@K and NDCG using train/test split on ratings
- **Deep Learning:** Explore Neural Collaborative Filtering (NCF) using embeddings and dot products

---

## 9. References

1. Ricci, F., Rokach, L., & Shapira, B. (2015). *Recommender Systems Handbook*. Springer.
2. Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix Factorization Techniques for Recommender Systems. *IEEE Computer*, 42(8), 3037.
3. GroupLens Research. MovieLens Datasets. https://grouplens.org/datasets/movielens/
4. Scikit-learn Documentation. https://scikit-learn.org/stable/
5. Streamlit Documentation. https://docs.streamlit.io/

---

Submitted in partial fulfilment of the Fundamentals of AI and ML course, VIT. | Ashish Kumar Rai | 24BAI10666
