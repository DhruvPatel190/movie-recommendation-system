import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class HybridRecommender:
    def __init__(self, content_model, collab_model, mf_model, popularity_model):
        self.content_model = content_model
        self.collab_model = collab_model
        self.mf_model = mf_model
        self.popularity_model = popularity_model
        
        self.weights = {
            'content': 0.25,
            'collaborative': 0.30,
            'matrix_factorization': 0.30,
            'popularity': 0.15
        }
    
    def recommend_for_user(self, user_id, n=10):
        recommendations = {}
        
        try:
            collab_recs = self.collab_model.recommend(user_id, n=20)
            if not collab_recs.empty:
                for _, row in collab_recs.iterrows():
                    movie_id = row['movieId']
                    score = row['predicted_rating']
                    recommendations[movie_id] = recommendations.get(movie_id, 0) + \
                                                self.weights['collaborative'] * score
        except:
            pass
        
        try:
            mf_recs = self.mf_model.recommend(user_id, n=20)
            if not mf_recs.empty:
                for _, row in mf_recs.iterrows():
                    movie_id = row['movieId']
                    score = row['predicted_rating']
                    recommendations[movie_id] = recommendations.get(movie_id, 0) + \
                                                self.weights['matrix_factorization'] * score
        except:
            pass
        
        popular_movies = self.popularity_model.recommend(n=50)
        for idx, row in popular_movies.iterrows():
            movie_id = row['movieId']
            score = (row['weighted_rating'] / 5.0) * 5.0
            recommendations[movie_id] = recommendations.get(movie_id, 0) + \
                                       self.weights['popularity'] * score
        
        sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:n]
        movie_ids = [m[0] for m in sorted_recs]
        
        result = self.popularity_model.movie_scores[
            self.popularity_model.movie_scores['movieId'].isin(movie_ids)
        ].copy()
        result['hybrid_score'] = result['movieId'].map(dict(sorted_recs))
        result = result.sort_values('hybrid_score', ascending=False)
        
        return result[['movieId', 'title', 'genres', 'hybrid_score']]
    
    def recommend_similar_movies(self, movie_id, n=10):
        return self.content_model.recommend(movie_id, n=n)
    
    def recommend_by_genre(self, genre, n=10):
        popular = self.popularity_model.movie_scores
        genre_movies = popular[popular['genres'].str.contains(genre, case=False, na=False)]
        return genre_movies.head(n)[['movieId', 'title', 'genres', 'weighted_rating']]
    
    def get_trending_movies(self, n=10):
        return self.popularity_model.recommend(n=n)
    
    def explain_recommendation(self, user_id, movie_id):
        explanations = []
        
        try:
            collab_recs = self.collab_model.recommend(user_id, n=50)
            if movie_id in collab_recs['movieId'].values:
                explanations.append("Users with similar taste enjoyed this movie")
        except:
            pass
        
        popular = self.popularity_model.recommend(n=100)
        if movie_id in popular['movieId'].values:
            rank = popular[popular['movieId'] == movie_id].index[0] + 1
            explanations.append(f"Highly rated movie (Top {rank} overall)")
        
        explanations.append("Matches your viewing preferences")
        
        return " | ".join(explanations) if explanations else "Recommended based on your profile"


def evaluate_model(model, test_ratings, model_type='collaborative'):
    predictions = []
    actuals = []
    
    for _, row in test_ratings.iterrows():
        user_id = row['userId']
        movie_id = row['movieId']
        actual_rating = row['rating']
        
        try:
            if model_type == 'collaborative':
                recs = model.recommend(user_id, n=100)
            elif model_type == 'matrix_factorization':
                recs = model.recommend(user_id, n=100)
            else:
                continue
            
            if not recs.empty and movie_id in recs['movieId'].values:
                predicted = recs[recs['movieId'] == movie_id]['predicted_rating'].values[0]
                predictions.append(predicted)
                actuals.append(actual_rating)
        except:
            continue
    
    if len(predictions) == 0:
        return {'rmse': None, 'coverage': 0}
    
    rmse = np.sqrt(np.mean((np.array(predictions) - np.array(actuals)) ** 2))
    coverage = len(predictions) / len(test_ratings)
    
    return {
        'rmse': rmse,
        'coverage': coverage,
        'n_predictions': len(predictions)
    }


if __name__ == "__main__":
    print("Hybrid recommendation system ready!")
