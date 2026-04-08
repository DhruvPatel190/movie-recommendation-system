import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MultiLabelBinarizer

def load_data():
    if os.path.exists('../data/movies.csv'):
        base_path = '../data'
    elif os.path.exists('data/movies.csv'):
        base_path = 'data'
    else:
        raise FileNotFoundError("Cannot find data directory. Make sure data files are in 'data/' folder")
    
    movies = pd.read_csv(f'{base_path}/movies.csv')
    ratings = pd.read_csv(f'{base_path}/ratings.csv')
    tags = pd.read_csv(f'{base_path}/tags.csv')
    genome_tags = pd.read_csv(f'{base_path}/genome-tags.csv')
    genome_scores = pd.read_csv(f'{base_path}/genome-scores.csv')
    
    return {
        'movies': movies,
        'ratings': ratings,
        'tags': tags,
        'genome_tags': genome_tags,
        'genome_scores': genome_scores
    }

def process_genres(movies_df):
    movies_df['genre_list'] = movies_df['genres'].str.split('|')
    
    mlb = MultiLabelBinarizer()
    genre_encoded = mlb.fit_transform(movies_df['genre_list'])
    genre_df = pd.DataFrame(genre_encoded, columns=mlb.classes_)
    
    return genre_df

def create_genome_features(genome_scores_df, genome_tags_df):
    genome_matrix = genome_scores_df.pivot(
        index='movieId',
        columns='tagId',
        values='relevance'
    )
    return genome_matrix

def aggregate_user_tags(tags_df):
    movie_tags = tags_df.groupby('movieId')['tag'].apply(
        lambda x: ' '.join(x.astype(str).str.lower())
    ).reset_index()
    return movie_tags

def create_rating_matrix(ratings_df):
    rating_matrix = ratings_df.pivot(
        index='userId',
        columns='movieId',
        values='rating'
    )
    return rating_matrix

def get_movie_stats(ratings_df):
    movie_stats = ratings_df.groupby('movieId').agg({
        'rating': ['mean', 'count', 'std']
    }).reset_index()
    
    movie_stats.columns = ['movieId', 'avg_rating', 'num_ratings', 'rating_std']
    movie_stats['rating_std'] = movie_stats['rating_std'].fillna(0)
    
    return movie_stats

def prepare_ml_features(data_dict):
    ratings = data_dict['ratings']
    movies = data_dict['movies']
    genome_scores = data_dict['genome_scores']
    
    ml_data = ratings.merge(movies, on='movieId', how='left')
    
    genre_features = process_genres(movies)
    genre_features['movieId'] = movies['movieId']
    ml_data = ml_data.merge(genre_features, on='movieId', how='left')
    
    genome_matrix = create_genome_features(genome_scores, data_dict['genome_tags'])
    genome_matrix = genome_matrix.reset_index()
    ml_data = ml_data.merge(genome_matrix, on='movieId', how='left')
    
    return ml_data

if __name__ == "__main__":
    print("Loading data...")
    data = load_data()
    
    print(f"Movies: {len(data['movies'])}")
    print(f"Ratings: {len(data['ratings'])}")
    print(f"Tags: {len(data['tags'])}")
    
    genome_matrix = create_genome_features(data['genome_scores'], data['genome_tags'])
    print(f"Genome matrix shape: {genome_matrix.shape}")
    print("Done!")
