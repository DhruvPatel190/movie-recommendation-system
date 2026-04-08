import sys
sys.path.append('..')

import streamlit as st
import pandas as pd
import numpy as np
import requests
from src.preprocessing import load_data, create_genome_features
from src.recommend import (
    PopularityRecommender,
    ContentBasedRecommender,
    CollaborativeFilteringRecommender,
    MatrixFactorizationRecommender
)
from src.hybrid_model import HybridRecommender

# TMDB API Configuration
TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"  # Free API key for demo
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

@st.cache_data
def get_movie_poster(movie_title, year=None):
    """Fetch movie poster from TMDB API"""
    try:
        # Clean title - remove year if present
        clean_title = movie_title.split('(')[0].strip()
        
        # Search for movie
        search_url = f"{TMDB_BASE_URL}/search/movie"
        params = {
            'api_key': TMDB_API_KEY,
            'query': clean_title
        }
        if year:
            params['year'] = year
        
        response = requests.get(search_url, params=params, timeout=5)
        if response.status_code == 200:
            results = response.json().get('results', [])
            if results:
                poster_path = results[0].get('poster_path')
                if poster_path:
                    return f"{TMDB_IMAGE_BASE_URL}{poster_path}"
        return None
    except:
        return None

st.set_page_config(
    page_title="Netflix Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {
        background-color: #141414;
    }
    .stButton>button {
        background-color: #e50914;
        color: white;
        border-radius: 4px;
        padding: 10px 20px;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #f40612;
    }
    .movie-card {
        background-color: #2f2f2f;
        padding: 20px;
        border-radius: 8px;
        margin: 15px 0;
        border: 1px solid #404040;
    }
    .movie-card h3 {
        color: #ffffff;
        margin-top: 0;
        font-size: 1.3em;
    }
    .movie-card p {
        color: #e5e5e5;
        margin: 8px 0;
        font-size: 0.95em;
    }
    .movie-card strong {
        color: #ffffff;
    }
    h1 {
        color: #e50914;
    }
    h2, h3 {
        color: #ffffff;
    }
    .stMarkdown {
        color: #e5e5e5;
    }
    div[data-testid="stMarkdownContainer"] p {
        color: #e5e5e5;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_all_data():
    data = load_data()
    genome_matrix = create_genome_features(data['genome_scores'], data['genome_tags'])
    return data, genome_matrix

@st.cache_resource
def train_models(_data, _genome_matrix):
    # Use smaller sample for faster app loading
    sample_size = 100000  # 100k ratings
    ratings_subset = _data['ratings'].sample(n=min(sample_size, len(_data['ratings'])), random_state=42)
    
    # Further limit users and movies for collaborative filtering to avoid memory issues
    top_users = ratings_subset['userId'].value_counts().head(500).index
    top_movies = ratings_subset['movieId'].value_counts().head(2000).index
    collab_ratings = ratings_subset[
        (ratings_subset['userId'].isin(top_users)) & 
        (ratings_subset['movieId'].isin(top_movies))
    ]
    
    st.write(f"Training models on {len(ratings_subset):,} ratings...")
    
    popularity_model = PopularityRecommender()
    popularity_model.fit(_data['ratings'], _data['movies'])
    st.write("✓ Popularity model trained")
    
    content_model = ContentBasedRecommender()
    content_model.fit(_data['movies'], _data['tags'], _genome_matrix)
    st.write("✓ Content-based model trained")
    
    collab_model = CollaborativeFilteringRecommender()
    collab_model.fit(collab_ratings, _data['movies'])
    st.write("✓ Collaborative filtering trained")
    
    mf_model = MatrixFactorizationRecommender(n_factors=30)
    mf_model.fit(collab_ratings, _data['movies'])
    st.write("✓ Matrix factorization trained")
    
    hybrid_model = HybridRecommender(
        content_model, collab_model, mf_model, popularity_model
    )
    
    return {
        'popularity': popularity_model,
        'content': content_model,
        'collaborative': collab_model,
        'matrix_factorization': mf_model,
        'hybrid': hybrid_model
    }

with st.spinner('Loading data and training models... This may take 1-2 minutes on first run.'):
    data, genome_matrix = load_all_data()
    models = train_models(data, genome_matrix)

st.success("Models loaded successfully!")

st.sidebar.title("🎬 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Trending Movies", "Find Similar Movies", "Search by Genre", "Model Info"]
)
if page == "Home":
    st.title("🎬 Netflix-Style Movie Recommender")
    st.markdown("### Discover your next favorite movie!")
    
    st.markdown("""
    <div style='background-color: #2f2f2f; padding: 20px; border-radius: 10px; margin: 20px 0;'>
        <p style='color: #e5e5e5; font-size: 1.1em;'>
        This system uses multiple ML approaches: content-based filtering, 
        collaborative filtering, matrix factorization, neural networks, and a hybrid system.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("🔥 Top Trending Movies")
    
    trending = models['popularity'].recommend(n=10)
    
    cols = st.columns(2)
    for idx, row in trending.iterrows():
        col = cols[idx % 2]
        with col:
            poster_url = get_movie_poster(row['title'])
            if poster_url:
                st.markdown(f"""
                <div class="movie-card">
                    <img src="{poster_url}" style="width: 100%; border-radius: 8px; margin-bottom: 10px;">
                    <h3>{row['title']}</h3>
                    <p><strong>Genres:</strong> {row['genres']}</p>
                    <p><strong>Rating:</strong> ⭐ {row['weighted_rating']:.2f}/5.0</p>
                    <p><strong>Ratings:</strong> {row['num_ratings']:,} users</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="movie-card">
                    <h3>{row['title']}</h3>
                    <p><strong>Genres:</strong> {row['genres']}</p>
                    <p><strong>Rating:</strong> ⭐ {row['weighted_rating']:.2f}/5.0</p>
                    <p><strong>Ratings:</strong> {row['num_ratings']:,} users</p>
                </div>
                """, unsafe_allow_html=True)

elif page == "Trending Movies":
    st.title("🔥 Trending Movies")
    st.markdown("Most popular movies based on ratings and popularity")
    
    n_movies = st.slider("Number of movies to show", 5, 50, 20)
    trending = models['popularity'].recommend(n=n_movies)
    
    for idx, row in trending.iterrows():
        poster_url = get_movie_poster(row['title'])
        
        col1, col2 = st.columns([1, 3])
        with col1:
            if poster_url:
                st.image(poster_url, use_container_width=True)
        with col2:
            st.markdown(f"""
            <div class="movie-card">
                <h3>{idx + 1}. {row['title']}</h3>
                <p><strong>Genres:</strong> {row['genres']}</p>
                <p><strong>Rating:</strong> ⭐ {row['weighted_rating']:.2f}/5.0</p>
                <p><strong>Number of Ratings:</strong> {row['num_ratings']:,}</p>
            </div>
            """, unsafe_allow_html=True)

elif page == "Find Similar Movies":
    st.title("🎯 Find Similar Movies")
    st.markdown("Get recommendations based on a movie you like")
    
    movie_titles = data['movies']['title'].tolist()
    selected_movie = st.selectbox(
        "Select a movie:",
        options=movie_titles,
        index=0
    )
    
    if st.button("Get Recommendations"):
        movie_id = data['movies'][data['movies']['title'] == selected_movie]['movieId'].values[0]
        recommendations = models['content'].recommend(movie_id, n=10)
        
        if not recommendations.empty:
            st.success(f"Movies similar to **{selected_movie}**:")
            
            for idx, row in recommendations.iterrows():
                poster_url = get_movie_poster(row['title'])
                
                col1, col2 = st.columns([1, 3])
                with col1:
                    if poster_url:
                        st.image(poster_url, use_container_width=True)
                with col2:
                    st.markdown(f"""
                    <div class="movie-card">
                        <h3>{row['title']}</h3>
                        <p><strong>Genres:</strong> {row['genres']}</p>
                        <p><strong>Similarity Score:</strong> {row['similarity_score']:.3f}</p>
                        <p><em>Similar genres, tags, and semantic features</em></p>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("No recommendations found for this movie.")

elif page == "Search by Genre":
    st.title("🎭 Search by Genre")
    st.markdown("Find top-rated movies in your favorite genre")
    
    all_genres = set()
    for genres in data['movies']['genres'].str.split('|'):
        if genres:
            all_genres.update(genres)
    all_genres = sorted(list(all_genres))
    
    selected_genre = st.selectbox("Select a genre:", all_genres)
    n_movies = st.slider("Number of movies", 5, 30, 10)
    
    if st.button("Search"):
        recommendations = models['hybrid'].recommend_by_genre(selected_genre, n=n_movies)
        
        if not recommendations.empty:
            st.success(f"Top {selected_genre} movies:")
            
            for idx, row in recommendations.iterrows():
                poster_url = get_movie_poster(row['title'])
                
                col1, col2 = st.columns([1, 3])
                with col1:
                    if poster_url:
                        st.image(poster_url, use_container_width=True)
                with col2:
                    st.markdown(f"""
                    <div class="movie-card">
                        <h3>{row['title']}</h3>
                        <p><strong>Genres:</strong> {row['genres']}</p>
                        <p><strong>Rating:</strong> ⭐ {row['weighted_rating']:.2f}/5.0</p>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning(f"No movies found for genre: {selected_genre}")

elif page == "Model Info":
    st.title("📊 Model Information")
    
    st.markdown("""
    <div class="movie-card">
        <h3>1. Popularity-Based</h3>
        <p>Weighted rating formula similar to IMDB. Good for cold start users.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="movie-card">
        <h3>2. Content-Based Filtering</h3>
        <p>Uses TF-IDF on genres/tags plus cosine similarity on genome vectors.</p>
        <p>Genome scores: 1128-dimensional semantic features for each movie.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="movie-card">
        <h3>3. Collaborative Filtering</h3>
        <p>Finds users with similar rating patterns and recommends what they liked.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="movie-card">
        <h3>4. Matrix Factorization</h3>
        <p>SVD decomposes ratings into user and movie latent factors.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="movie-card">
        <h3>5. Neural Collaborative Filtering</h3>
        <p>Deep learning with embeddings. Learns complex user-movie interactions.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="movie-card">
        <h3>6. Hybrid System</h3>
        <p>Combines all models: Content (25%), Collaborative (30%), MF (30%), Popularity (15%)</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.info("Dataset: MovieLens with genome tag relevance scores")

st.sidebar.markdown("---")
st.sidebar.info("""
Built with Python, Scikit-learn, TensorFlow, and Streamlit.

Dataset: MovieLens
""")
