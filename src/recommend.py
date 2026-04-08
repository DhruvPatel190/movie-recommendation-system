import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix

class PopularityRecommender:
    def __init__(self):
        self.movie_scores = None
    
    def fit(self, ratings_df, movies_df):
        movie_stats = ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        movie_stats.columns = ['movieId', 'avg_rating', 'num_ratings']
        
        C = ratings_df['rating'].mean()
        m = movie_stats['num_ratings'].quantile(0.25)
        
        movie_stats['weighted_rating'] = (
            (movie_stats['num_ratings'] / (movie_stats['num_ratings'] + m)) * movie_stats['avg_rating'] +
            (m / (movie_stats['num_ratings'] + m)) * C
        )
        
        self.movie_scores = movie_stats.merge(movies_df[['movieId', 'title', 'genres']], on='movieId')
        self.movie_scores = self.movie_scores.sort_values('weighted_rating', ascending=False)
    
    def recommend(self, n=10):
        return self.movie_scores.head(n)[['movieId', 'title', 'genres', 'weighted_rating', 'num_ratings']]


class ContentBasedRecommender:
    def __init__(self):
        self.tfidf_matrix = None
        self.genome_features = None
        self.movies_df = None
        self.movie_indices = None
    
    def fit(self, movies_df, tags_df, genome_matrix):
        self.movies_df = movies_df.copy()
        
        movie_tags = tags_df.groupby('movieId')['tag'].apply(
            lambda x: ' '.join(str(tag).lower() for tag in x if pd.notna(tag))
        ).reset_index()
        
        self.movies_df = self.movies_df.merge(movie_tags, on='movieId', how='left')
        self.movies_df['tag'] = self.movies_df['tag'].fillna('')
        self.movies_df['content'] = self.movies_df['genres'] + ' ' + self.movies_df['tag']
        
        tfidf = TfidfVectorizer(stop_words='english', max_features=500)
        self.tfidf_matrix = tfidf.fit_transform(self.movies_df['content'])
        
        genome_df = genome_matrix.reset_index()
        genome_df = self.movies_df[['movieId']].merge(genome_df, on='movieId', how='left')
        self.genome_features = genome_df.drop('movieId', axis=1).fillna(0).values
        
        self.movie_indices = pd.Series(
            self.movies_df.index,
            index=self.movies_df['movieId']
        )
    
    def recommend(self, movie_id, n=10):
        if movie_id not in self.movie_indices:
            return pd.DataFrame()
        
        idx = self.movie_indices[movie_id]
        
        text_sim = cosine_similarity(self.tfidf_matrix[idx:idx+1], self.tfidf_matrix).flatten()
        genome_sim = cosine_similarity(self.genome_features[idx:idx+1], self.genome_features).flatten()
        
        combined_sim = 0.6 * genome_sim + 0.4 * text_sim
        
        sim_scores = list(enumerate(combined_sim))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:n+1]
        
        movie_indices = [i[0] for i in sim_scores]
        recommendations = self.movies_df.iloc[movie_indices][['movieId', 'title', 'genres']].copy()
        recommendations['similarity_score'] = [i[1] for i in sim_scores]
        
        return recommendations


class CollaborativeFilteringRecommender:
    def __init__(self):
        self.rating_matrix = None
        self.user_similarity = None
        self.movies_df = None
    
    def fit(self, ratings_df, movies_df):
        self.movies_df = movies_df
        self.rating_matrix = ratings_df.pivot(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        
        self.user_similarity = cosine_similarity(self.rating_matrix)
    
    def recommend(self, user_id, n=10):
        if user_id not in self.rating_matrix.index:
            return pd.DataFrame()
        
        user_idx = self.rating_matrix.index.get_loc(user_id)
        sim_scores = self.user_similarity[user_idx]
        
        user_ratings = self.rating_matrix.iloc[user_idx]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        predictions = {}
        for movie_id in unrated_movies:
            movie_ratings = self.rating_matrix[movie_id]
            rated_users = movie_ratings[movie_ratings > 0]
            
            if len(rated_users) == 0:
                continue
            
            rated_user_indices = [self.rating_matrix.index.get_loc(uid) for uid in rated_users.index]
            similarities = sim_scores[rated_user_indices]
            
            if similarities.sum() == 0:
                continue
            
            predicted_rating = np.dot(similarities, rated_users.values) / similarities.sum()
            predictions[movie_id] = predicted_rating
        
        top_movies = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:n]
        movie_ids = [m[0] for m in top_movies]
        
        recommendations = self.movies_df[self.movies_df['movieId'].isin(movie_ids)].copy()
        recommendations['predicted_rating'] = recommendations['movieId'].map(dict(top_movies))
        recommendations = recommendations.sort_values('predicted_rating', ascending=False)
        
        return recommendations[['movieId', 'title', 'genres', 'predicted_rating']]


class MatrixFactorizationRecommender:
    def __init__(self, n_factors=50):
        self.n_factors = n_factors
        self.svd = None
        self.user_factors = None
        self.movie_factors = None
        self.rating_matrix = None
        self.movies_df = None
    
    def fit(self, ratings_df, movies_df):
        self.movies_df = movies_df
        
        self.rating_matrix = ratings_df.pivot(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        
        self.svd = TruncatedSVD(n_components=self.n_factors, random_state=42)
        self.user_factors = self.svd.fit_transform(self.rating_matrix)
        self.movie_factors = self.svd.components_.T
    
    def recommend(self, user_id, n=10):
        if user_id not in self.rating_matrix.index:
            return pd.DataFrame()
        
        user_idx = self.rating_matrix.index.get_loc(user_id)
        user_vector = self.user_factors[user_idx]
        predicted_ratings = np.dot(user_vector, self.movie_factors.T)
        
        user_ratings = self.rating_matrix.iloc[user_idx]
        unrated_indices = np.where(user_ratings == 0)[0]
        
        unrated_predictions = [(self.rating_matrix.columns[i], predicted_ratings[i]) 
                               for i in unrated_indices]
        top_movies = sorted(unrated_predictions, key=lambda x: x[1], reverse=True)[:n]
        
        movie_ids = [m[0] for m in top_movies]
        recommendations = self.movies_df[self.movies_df['movieId'].isin(movie_ids)].copy()
        recommendations['predicted_rating'] = recommendations['movieId'].map(dict(top_movies))
        recommendations = recommendations.sort_values('predicted_rating', ascending=False)
        
        return recommendations[['movieId', 'title', 'genres', 'predicted_rating']]


if __name__ == "__main__":
    print("Recommendation models ready!")
