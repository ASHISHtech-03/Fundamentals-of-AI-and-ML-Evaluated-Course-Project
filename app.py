import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.linalg import svds
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch – Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
h1, h2 {
    font-family: 'Bebas Neue', cursive;
    letter-spacing: 2px;
}
.big-title {
    font-family: 'Bebas Neue', cursive;
    font-size: 3.5rem;
    color: #E50914;
    letter-spacing: 4px;
    margin-bottom: 0;
}
.subtitle {
    color: #aaa;
    font-size: 1rem;
    margin-top: 0;
}
.card {
    background: #1a1a2e;
    border-radius: 12px;
    padding: 1.2rem;
    margin: 0.5rem 0;
    border-left: 4px solid #E50914;
}
.card-title {
    font-weight: 600;
    font-size: 1rem;
    color: #fff;
    margin-bottom: 4px;
}
.card-meta {
    color: #aaa;
    font-size: 0.82rem;
}
.badge {
    background: #E50914;
    color: white;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 4px;
}
.metric-box {
    background: #111;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    border: 1px solid #333;
}
.stButton > button {
    background: #E50914;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    width: 100%;
}
.stButton > button:hover {
    background: #b0060f;
}
</style>
""", unsafe_allow_html=True)


# ── Data Loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    # MovieLens small dataset – embedded sample for demo
    # In production: download from https://grouplens.org/datasets/movielens/
    movies_data = {
        'movieId': list(range(1, 51)),
        'title': [
            'The Shawshank Redemption (1994)', 'The Godfather (1972)',
            'The Dark Knight (2008)', 'Pulp Fiction (1994)',
            'Schindler\'s List (1993)', 'The Lord of the Rings: The Return of the King (2003)',
            'Forrest Gump (1994)', 'Inception (2010)',
            'The Matrix (1999)', 'Goodfellas (1990)',
            'Interstellar (2014)', 'Fight Club (1999)',
            'The Silence of the Lambs (1991)', 'Se7en (1995)',
            'The Lion King (1994)', 'Spirited Away (2001)',
            'Saving Private Ryan (1998)', 'Gladiator (2000)',
            'The Green Mile (1999)', 'Whiplash (2014)',
            'The Prestige (2006)', 'Django Unchained (2012)',
            'The Avengers (2012)', 'Iron Man (2008)',
            'Avatar (2009)', 'Titanic (1997)',
            'Jurassic Park (1993)', 'The Truman Show (1998)',
            'A Beautiful Mind (2001)', 'Braveheart (1995)',
            'Catch Me If You Can (2002)', 'The Departed (2006)',
            'No Country for Old Men (2007)', 'There Will Be Blood (2007)',
            'Parasite (2019)', 'Joker (2019)',
            'Avengers: Endgame (2019)', 'Spider-Man: Into the Spider-Verse (2018)',
            'Coco (2017)', 'Get Out (2017)',
            'Mad Max: Fury Road (2015)', 'The Revenant (2015)',
            'La La Land (2016)', 'Moonlight (2016)',
            'Hereditary (2018)', '1917 (2019)',
            'Once Upon a Time in Hollywood (2019)', 'Knives Out (2019)',
            'Ford v Ferrari (2019)', 'Jojo Rabbit (2019)'
        ],
        'genres': [
            'Drama', 'Crime|Drama', 'Action|Crime|Drama', 'Crime|Drama',
            'Biography|Drama|History', 'Action|Adventure|Drama',
            'Drama|Romance', 'Action|Adventure|Sci-Fi',
            'Action|Sci-Fi', 'Biography|Crime|Drama',
            'Adventure|Drama|Sci-Fi', 'Drama|Mystery|Thriller',
            'Crime|Drama|Thriller', 'Crime|Drama|Mystery',
            'Animation|Adventure|Drama', 'Animation|Adventure|Family',
            'Drama|War', 'Action|Adventure|Drama',
            'Crime|Drama|Fantasy', 'Drama|Music',
            'Drama|Mystery|Sci-Fi', 'Drama|Western',
            'Action|Adventure|Sci-Fi', 'Action|Adventure|Sci-Fi',
            'Action|Adventure|Fantasy', 'Drama|Romance',
            'Action|Adventure|Sci-Fi', 'Drama|Sci-Fi',
            'Biography|Drama', 'Biography|Drama|History',
            'Biography|Crime|Drama', 'Crime|Drama|Mystery',
            'Crime|Drama|Thriller', 'Drama',
            'Comedy|Drama|Thriller', 'Crime|Drama|Thriller',
            'Action|Adventure|Drama', 'Animation|Action|Adventure',
            'Animation|Adventure|Family', 'Horror|Mystery|Thriller',
            'Action|Adventure|Sci-Fi', 'Adventure|Drama|History',
            'Drama|Music|Romance', 'Drama',
            'Drama|Horror|Mystery', 'Drama|War',
            'Comedy|Drama', 'Comedy|Crime|Drama|Mystery',
            'Action|Biography|Drama', 'Comedy|Drama|War'
        ]
    }

    ratings_data = {
        'userId': [1,1,1,1,1,2,2,2,2,2,3,3,3,3,3,4,4,4,4,4,
                   5,5,5,5,5,6,6,6,6,6,7,7,7,7,7,8,8,8,8,8,
                   9,9,9,9,9,10,10,10,10,10],
        'movieId': [1,3,8,11,35,2,4,6,10,32,7,9,12,13,34,
                    15,16,17,19,38,20,21,22,23,37,24,25,26,27,28,
                    29,30,31,33,36,39,40,41,42,43,44,45,46,47,48,
                    1,3,5,9,50],
        'rating':  [5,4,5,5,4,5,4,5,4,5,4,5,4,3,5,
                    4,5,4,5,5,5,4,4,3,4,4,3,5,4,4,
                    5,4,4,5,4,4,5,4,3,4,5,4,4,3,5,
                    5,4,5,5,4]
    }

    movies_df = pd.DataFrame(movies_data)
    ratings_df = pd.DataFrame(ratings_data)
    return movies_df, ratings_df


# ── Content-Based Filtering ───────────────────────────────────────────────────
@st.cache_data
def build_content_model(movies_df):
    tfidf = TfidfVectorizer(token_pattern=r'[^|]+')
    tfidf_matrix = tfidf.fit_transform(movies_df['genres'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(movies_df.index, index=movies_df['title']).drop_duplicates()
    return cosine_sim, indices


def content_based_recommend(title, movies_df, cosine_sim, indices, n=5):
    if title not in indices:
        return pd.DataFrame()
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    result = movies_df.iloc[movie_indices][['title', 'genres']].copy()
    result['similarity'] = [round(s[1], 3) for s in sim_scores]
    return result


# ── Collaborative Filtering (SVD) ─────────────────────────────────────────────
@st.cache_data
def build_collab_model(movies_df, ratings_df):
    user_movie_matrix = ratings_df.pivot_table(
        index='userId', columns='movieId', values='rating'
    ).fillna(0)
    matrix = user_movie_matrix.values
    user_ratings_mean = np.mean(matrix, axis=1)
    matrix_demeaned = matrix - user_ratings_mean.reshape(-1, 1)
    k = min(10, min(matrix_demeaned.shape) - 1)
    U, sigma, Vt = svds(matrix_demeaned, k=k)
    sigma = np.diag(sigma)
    predicted = np.dot(np.dot(U, sigma), Vt) + user_ratings_mean.reshape(-1, 1)
    predicted_df = pd.DataFrame(predicted, columns=user_movie_matrix.columns,
                                index=user_movie_matrix.index)
    return predicted_df, user_movie_matrix


def collab_recommend(user_id, movies_df, predicted_df, user_movie_matrix, n=5):
    if user_id not in predicted_df.index:
        return pd.DataFrame()
    user_row = user_movie_matrix.loc[user_id]
    already_rated = user_row[user_row > 0].index.tolist()
    preds = predicted_df.loc[user_id].drop(already_rated, errors='ignore')
    top_preds = preds.nlargest(n)
    result = movies_df[movies_df['movieId'].isin(top_preds.index)][['title', 'genres']].copy()
    result['predicted_rating'] = result['movieId'].map(top_preds).values if 'movieId' in result.columns else [
        round(top_preds[mid], 2) for mid in movies_df[movies_df['movieId'].isin(top_preds.index)]['movieId']
    ]
    result = movies_df[movies_df['movieId'].isin(top_preds.index)].copy()
    result['predicted_rating'] = [round(top_preds.get(mid, 0), 2) for mid in result['movieId']]
    return result[['title', 'genres', 'predicted_rating']].sort_values('predicted_rating', ascending=False)


# ── Load everything ───────────────────────────────────────────────────────────
movies_df, ratings_df = load_data()
cosine_sim, indices = build_content_model(movies_df)
predicted_df, user_movie_matrix = build_collab_model(movies_df, ratings_df)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="big-title">CINE<br>MATCH</div>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-Powered Movie Recommender</p>', unsafe_allow_html=True)
    st.markdown("---")

    method = st.radio(
        "🔧 Recommendation Method",
        ["Content-Based Filtering", "Collaborative Filtering", "Compare Both"],
        index=0
    )

    st.markdown("---")
    n_recs = st.slider("Number of recommendations", 3, 10, 5)

    st.markdown("---")
    st.markdown("**About this app**")
    st.markdown("""
    Built with:
    - 🐍 Python + Scikit-learn
    - 📊 TF-IDF + Cosine Similarity
    - 🧮 SVD Matrix Factorization
    - 🎈 Streamlit
    """)


# ── Main Content ──────────────────────────────────────────────────────────────
st.markdown('<h1 class="big-title">🎬 CINEMATCH</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">A Movie Recommendation System using Content-Based & Collaborative Filtering</p>', unsafe_allow_html=True)
st.markdown("---")

# Stats row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🎥 Movies", len(movies_df))
with col2:
    st.metric("👤 Users", ratings_df['userId'].nunique())
with col3:
    st.metric("⭐ Ratings", len(ratings_df))
with col4:
    st.metric("📊 Methods", "2 (CB + CF)")

st.markdown("---")

# ── Content-Based ──────────────────────────────────────────────────────────────
if method in ["Content-Based Filtering", "Compare Both"]:
    st.markdown("## 🎯 Content-Based Filtering")
    st.markdown("*Recommends movies with similar genres to one you already like.*")

    selected_movie = st.selectbox(
        "Pick a movie you enjoyed:",
        sorted(movies_df['title'].tolist()),
        key="cb_select"
    )

    if st.button("Get Content-Based Recommendations", key="cb_btn"):
        results = content_based_recommend(selected_movie, movies_df, cosine_sim, indices, n_recs)
        if not results.empty:
            st.markdown(f"**Because you liked** `{selected_movie}`, you might also enjoy:")
            for _, row in results.iterrows():
                genres = row['genres'].split('|')
                badges = ' '.join([f'<span class="badge">{g}</span>' for g in genres])
                st.markdown(f"""
                <div class="card">
                    <div class="card-title">🎬 {row['title']}</div>
                    <div class="card-meta">{badges}</div>
                    <div class="card-meta" style="margin-top:6px">Similarity Score: <b>{row['similarity']}</b></div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Could not find recommendations for that movie.")

    st.markdown("---")


# ── Collaborative Filtering ────────────────────────────────────────────────────
if method in ["Collaborative Filtering", "Compare Both"]:
    st.markdown("## 👥 Collaborative Filtering (SVD)")
    st.markdown("*Recommends movies based on what users with similar taste have enjoyed.*")

    user_id = st.selectbox(
        "Select a User ID:",
        sorted(ratings_df['userId'].unique().tolist()),
        key="cf_select"
    )

    if st.button("Get Collaborative Recommendations", key="cf_btn"):
        # Show what user has rated
        user_ratings = ratings_df[ratings_df['userId'] == user_id].merge(
            movies_df[['movieId', 'title']], on='movieId'
        )
        with st.expander(f"📋 User {user_id}'s rated movies ({len(user_ratings)} total)"):
            for _, row in user_ratings.iterrows():
                stars = "⭐" * int(row['rating'])
                st.markdown(f"- {row['title']} — {stars} ({row['rating']}/5)")

        results = collab_recommend(user_id, movies_df, predicted_df, user_movie_matrix, n_recs)
        if not results.empty:
            st.markdown(f"**Predicted top picks for User {user_id}:**")
            for _, row in results.iterrows():
                genres = row['genres'].split('|')
                badges = ' '.join([f'<span class="badge">{g}</span>' for g in genres])
                st.markdown(f"""
                <div class="card">
                    <div class="card-title">🎬 {row['title']}</div>
                    <div class="card-meta">{badges}</div>
                    <div class="card-meta" style="margin-top:6px">Predicted Rating: <b>{row['predicted_rating']}/5</b></div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Could not generate recommendations for this user.")

    st.markdown("---")


# ── Compare Both ──────────────────────────────────────────────────────────────
if method == "Compare Both":
    st.markdown("## ⚖️ Approach Comparison")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Content-Based Filtering**
        | | |
        |---|---|
        | Input | A movie title |
        | How | Compares genre vectors using TF-IDF + Cosine Similarity |
        | Strength | Works with no user data |
        | Weakness | Only recommends similar genres |
        """)
    with col2:
        st.markdown("""
        **Collaborative Filtering (SVD)**
        | | |
        |---|---|
        | Input | A user ID |
        | How | Decomposes ratings matrix using SVD |
        | Strength | Discovers unexpected recommendations |
        | Weakness | Needs sufficient rating data |
        """)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#555;font-size:0.8rem;'>"
    "CineMatch · Built for Fundamentals of AI & ML · "
    "Powered by MovieLens Dataset · Scikit-learn · Streamlit"
    "</p>",
    unsafe_allow_html=True
)
