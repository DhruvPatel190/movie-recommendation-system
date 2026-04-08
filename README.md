# 🎬 Netflix-Style Movie Recommendation System

A comprehensive machine learning portfolio project demonstrating multiple recommendation approaches, from classical ML to deep learning.

## 📋 Project Overview

This project implements a hybrid movie recommendation system using the MovieLens dataset with genome scores. It showcases:

- Classical machine learning algorithms (Linear Regression, KNN, Random Forest)
- Content-based filtering with TF-IDF and semantic features
- Collaborative filtering (user-based)
- Matrix factorization with SVD
- Neural collaborative filtering with TensorFlow
- Hybrid recommendation system combining all approaches
- Interactive Streamlit web application

## 🎯 Key Features

### Advanced Feature Engineering
- **Genome Tag Scores**: 1128-dimensional semantic movie embeddings representing mood, theme, and style
- **Genre Encoding**: Multi-label binary features
- **User Statistics**: Average ratings, rating counts, rating variance
- **Movie Statistics**: Popularity metrics and rating distributions

### Multiple Recommendation Models

1. **Popularity-Based**: Weighted rating formula (IMDB-style)
2. **Content-Based**: TF-IDF + cosine similarity on genome vectors
3. **Collaborative Filtering**: User-user similarity
4. **Matrix Factorization**: SVD with latent factors
5. **Neural Collaborative Filtering**: Deep learning with embeddings
6. **Hybrid System**: Weighted ensemble of all models

## 📊 Dataset

**MovieLens Dataset** with the following files:

- `movies.csv`: Movie IDs, titles, and genres
- `ratings.csv`: User ratings (userId, movieId, rating, timestamp)
- `tags.csv`: User-generated tags
- `genome-tags.csv`: Tag IDs and descriptions (1128 tags)
- `genome-scores.csv`: Relevance scores for each movie-tag pair

### What are Genome Scores?

Genome scores are the most powerful feature in this dataset. Each movie has 1128 relevance scores (0-1 scale) representing how strongly it relates to semantic attributes like:

- **Mood**: dark, uplifting, suspenseful, heartwarming
- **Themes**: revenge, coming of age, dystopia, redemption
- **Style**: visually stunning, dialogue-driven, plot twist
- **Elements**: strong female lead, ensemble cast, based on book

These act as semantic movie embeddings, similar to word2vec for text.

## 🏗️ Project Structure

```
netflix-recommender-system/
│
├── data/                          # Dataset files
│   ├── movies.csv
│   ├── ratings.csv
│   ├── tags.csv
│   ├── genome-tags.csv
│   └── genome-scores.csv
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_EDA.ipynb              # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_classical_ml_models.ipynb
│   ├── 04_content_based_model.ipynb
│   ├── 05_collaborative_filtering.ipynb
│   ├── 06_matrix_factorization.ipynb
│   └── 07_neural_collaborative_filtering.ipynb
│
├── src/                           # Source code
│   ├── preprocessing.py          # Data loading and feature engineering
│   ├── recommend.py              # Recommendation models
│   └── hybrid_model.py           # Hybrid system and evaluation
│
├── models/                        # Saved models
│
├── streamlit_app/                # Web application
│   └── app.py
│
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8+
```

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd netflix-recommender-system
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the MovieLens dataset and place files in the `data/` directory

### Running the Project

#### Jupyter Notebooks

Explore the notebooks in order:

```bash
jupyter notebook
```

1. `01_EDA.ipynb` - Understand the dataset
2. `02_feature_engineering.ipynb` - Create features
3. `03_classical_ml_models.ipynb` - Train ML models
4. `04_content_based_model.ipynb` - Content-based filtering
5. `05_collaborative_filtering.ipynb` - Collaborative filtering
6. `06_matrix_factorization.ipynb` - Matrix factorization
7. `07_neural_collaborative_filtering.ipynb` - Deep learning

#### Streamlit Web App

Launch the interactive web application:

```bash
cd streamlit_app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 🧠 Machine Learning Models

### 1. Classical ML Models

**Linear Regression**
- Baseline model learning linear relationships
- Features: userId, movieId, movie statistics

**K-Nearest Neighbors**
- Instance-based learning
- Finds similar (user, movie) pairs

**Random Forest**
- Ensemble of decision trees
- Captures non-linear patterns
- Feature importance analysis

### 2. Content-Based Filtering

- **Text Features**: TF-IDF on genres and user tags
- **Semantic Features**: Cosine similarity on genome vectors
- **Hybrid Similarity**: 60% genome + 40% text
- **Use Case**: "Find movies like this one"

### 3. Collaborative Filtering

- **Approach**: User-user similarity
- **Similarity Metric**: Cosine similarity on rating vectors
- **Prediction**: Weighted average from similar users
- **Use Case**: Personalized recommendations

### 4. Matrix Factorization (SVD)

- **Decomposition**: User-movie matrix → user factors × movie factors
- **Latent Factors**: 50 hidden dimensions
- **Interpretation**: Factors represent hidden preferences (e.g., action intensity, emotional depth)
- **Prediction**: Dot product of user and movie vectors

### 5. Neural Collaborative Filtering

**Architecture**:
```
User Input → Embedding (50-dim) ─┐
                                  ├─→ Concat → Dense(128) → Dense(64) → Dense(32) → Output
Movie Input → Embedding (50-dim) ─┘
```

- **Embeddings**: Learned representations of users and movies
- **Dense Layers**: Learn complex non-linear interactions
- **Loss**: Mean Squared Error (MSE)
- **Optimizer**: Adam

### 6. Hybrid System

Combines all models with weighted scores:
- Content-Based: 25%
- Collaborative Filtering: 30%
- Matrix Factorization: 30%
- Popularity: 15%

## 📈 Model Evaluation

Metrics used:
- **RMSE** (Root Mean Squared Error): Prediction accuracy
- **MAE** (Mean Absolute Error): Average prediction error
- **Coverage**: Percentage of items that can be recommended
- **Precision@K**: Relevance of top-K recommendations

## 🎨 Streamlit Application Features

### Pages

1. **Home**: Overview and trending movies
2. **Trending Movies**: Top-rated popular movies
3. **Find Similar Movies**: Content-based recommendations
4. **Search by Genre**: Genre-filtered recommendations
5. **Model Info**: Detailed model explanations

### UI Features

- Netflix-style dark theme
- Movie cards with ratings and genres
- Interactive movie selection
- Real-time recommendations
- Model comparison dashboard

## 💡 Key Insights

1. **Genome scores** provide rich semantic features beyond genres
2. **Hybrid systems** outperform individual models
3. **Matrix factorization** handles sparsity well
4. **Neural networks** learn complex patterns but require more data
5. **Content-based** works for cold-start users
6. **Collaborative filtering** discovers diverse content

## 🎓 Learning Outcomes

This project demonstrates:

- Feature engineering with text and numerical data
- Multiple ML paradigms (supervised, unsupervised, deep learning)
- Similarity metrics (cosine, Euclidean)
- Dimensionality reduction (SVD)
- Neural network architectures
- Model evaluation and comparison
- Production-ready web application

## 🔮 Future Enhancements

- Add user authentication and personalized dashboards
- Implement real-time model updates
- Add A/B testing framework
- Include movie posters using TMDB API
- Deploy to cloud (AWS/GCP/Heroku)
- Add explainable AI features
- Implement session-based recommendations

## 📚 References

- MovieLens Dataset: https://grouplens.org/datasets/movielens/
- Neural Collaborative Filtering: He et al., 2017
- Matrix Factorization Techniques: Koren et al., 2009
- Content-Based Filtering: Lops et al., 2011

## 👨‍💻 Author

Built as a machine learning portfolio project demonstrating end-to-end recommendation system development.

## 📄 License

This project is for educational and portfolio purposes.

---

**Note**: This is a portfolio project showcasing ML/DL skills. The code is intentionally kept clean and well-commented for interview discussions and educational purposes.
