import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from surprise import Dataset, Reader, KNNBasic
from surprise.model_selection import train_test_split
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.decomposition import PCA
from sklearn.preprocessing import MultiLabelBinarizer
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
import difflib
import numpy as np

# Load Data
ratings = pd.read_csv("ratings.csv")
movies = pd.read_csv("movies.csv")
tags = pd.read_csv("tags.csv")
df = pd.merge(ratings, movies, on="movieId")

st.title("🎬 MovieLens Recommendation & Analytics Dashboard")
st.write("This dashboard demonstrates Collaborative Filtering, Association Rules, Hybrid Recommendations, and various Analytics on the MovieLens dataset.")

# Tabs for separation
tab1, tab2 = st.tabs(["🎯 Recommendation Engines", "📊 Analytics & Visualizations"])

# -------------------- TAB 1: RECOMMENDATION ENGINES --------------------
with tab1:
    st.header("Recommendation Engines")

    # Collaborative Filtering
    st.subheader("🔹 Collaborative Filtering (User-based)")
    reader = Reader(rating_scale=(0.5, 5))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.2)
    algo = KNNBasic(sim_options={'user_based': True})
    algo.fit(trainset)

    user_id = st.number_input("Enter User ID", min_value=1, max_value=int(ratings['userId'].max()), value=1, key="user_id_input")
    user_movies = ratings[ratings['userId'] == user_id]['movieId'].tolist()
    all_movies = ratings['movieId'].unique()
    unwatched = [m for m in all_movies if m not in user_movies]

    predictions = [algo.predict(user_id, m) for m in unwatched]
    top_predictions = sorted(predictions, key=lambda x: x.est, reverse=True)[:5]
    recommended_ids = [pred.iid for pred in top_predictions]
    recommended_movies = movies[movies['movieId'].isin(recommended_ids)]

    st.write("Top 5 Recommended Movies for User", user_id)
    st.table(recommended_movies[['movieId','title','genres']])

    # Association Rules
    st.subheader("🔹 Association Rules (Apriori)")
    popular_movies = df['title'].value_counts().head(50).index
    df_small = df[df['title'].isin(popular_movies)]
    basket = df_small.groupby(['userId','title'])['rating'].count().unstack().fillna(0)
    basket = basket.astype(bool)

    frequent_items = apriori(basket, min_support=0.2, use_colnames=True)
    rules = association_rules(frequent_items, metric="lift", min_threshold=1)
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

    st.write("Sample Association Rules")
    st.table(rules[['antecedents','consequents','support','confidence','lift']].head(10))

    # Hybrid Recommendations
    st.subheader("🔹 Hybrid Recommendations")
    tfidf = TfidfVectorizer(stop_words='english')
    movies['genres'] = movies['genres'].apply(lambda x: ' '.join(x) if isinstance(x, list) else str(x))
    tfidf_matrix = tfidf.fit_transform(movies['genres'])
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

    def get_closest_movie(title, movie_titles):
        matches = difflib.get_close_matches(title, movie_titles, n=1, cutoff=0.1)
        return matches[0] if matches else None

    def get_content_based_recommendations(title, cosine_sim=cosine_sim):
        try:
            idx = indices[title]
        except KeyError:
            return []
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:11]
        movie_indices = [i[0] for i in sim_scores]
        return movies['title'].iloc[movie_indices].tolist()

    def get_collaborative_recommendations(movie_title, user_movie_matrix=df.pivot_table(index='userId', columns='title', values='rating').fillna(0), n_recommendations=5):
        if movie_title not in user_movie_matrix.columns:
            return []
        movie_similarity = cosine_similarity(user_movie_matrix.T)
        movie_similarity_df = pd.DataFrame(movie_similarity, index=user_movie_matrix.columns, columns=user_movie_matrix.columns)
        similar_movies = movie_similarity_df[movie_title].sort_values(ascending=False)[1:n_recommendations+1]
        return similar_movies.index.tolist()

    movie_input = st.text_input("Enter a movie title for hybrid recommendations", "Toy Story (1995)", key="movie_input")
    if movie_input:
        closest_match = get_closest_movie(movie_input, movies['title'].unique())
        if closest_match:
            st.write(f"Closest Match: {closest_match}")
            st.write("**Content-based Recommendations:**")
            st.write(get_content_based_recommendations(closest_match))
            st.write("**Collaborative Recommendations:**")
            st.write(get_collaborative_recommendations(closest_match))
        else:
            st.write("Movie not found. Try another title.")

# -------------------- TAB 2: ANALYTICS & VISUALIZATIONS --------------------
with tab2:
    st.header("Analytics & Visualizations")

    analysis_choice = st.selectbox(
        "Choose an analysis:",
        [
            "Ratings Distribution",
            "Top 10 Most Rated Movies",
            "Most Rated Movies",
            "PCA Clustering of Genres",
            "Hierarchical Clustering (Dendrogram)",
            "Decision Tree (High vs Low Rating)",
            "Correlation Heatmap"
        ],
        key="analysis_choice"
    )

    if analysis_choice == "Ratings Distribution":
        st.subheader("📊 Ratings Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df['rating'], bins=10, kde=False, ax=ax)
        st.pyplot(fig)

    elif analysis_choice == "Most Rated Movies":
        st.subheader("🏆 Most Rated Movies")
        top_movies = df['title'].value_counts().head(10)
        st.table(top_movies)

    elif analysis_choice == "PCA Clustering of Genres":
        st.subheader("🔹 PCA Clustering of Movies by Genre")
        movies['genres'] = movies['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else x)
        mlb = MultiLabelBinarizer()
        genre_matrix = mlb.fit_transform(movies['genres'])
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(genre_matrix)
        fig, ax = plt.subplots()
        ax.scatter(reduced[:,0], reduced[:,1], alpha=0.5)
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.set_title("Movie Clusters by Genre Preferences")
        st.pyplot(fig)

    elif analysis_choice == "Hierarchical Clustering (Dendrogram)":
        st.subheader("🔹 Hierarchical Clustering Dendrogram")
        mlb = MultiLabelBinarizer()
        genre_matrix = mlb.fit_transform(movies['genres'])
        movie_features = pd.DataFrame(genre_matrix, columns=mlb.classes_)
        movie_features['mean_rating'] = df.groupby('movieId')['rating'].transform('mean')
        movie_features['movieId'] = df['movieId']
        movie_features = movie_features.drop_duplicates(subset=['movieId']).set_index('movieId')
        linked = linkage(movie_features, method='ward')
        fig, ax = plt.subplots(figsize=(12, 5))
        dendrogram(linked, truncate_mode='lastp', p=20, leaf_rotation=45, leaf_font_size=10, ax=ax)
        ax.set_title("Movie Clustering Dendrogram (Top 20 Clusters)")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Distance")
        st.pyplot(fig)

    elif analysis_choice == "Decision Tree (High vs Low Rating)":
        st.subheader("🔹 Decision Tree: Predicting High-Rated Movies")
        mlb = MultiLabelBinarizer()
        genre_matrix = mlb.fit_transform(movies['genres'])
        movie_features = pd.DataFrame(genre_matrix, columns=mlb.classes_)
        movie_features['mean_rating'] = df.groupby('movieId')['rating'].transform('mean')
        movie_features['movieId'] = df['movieId']
        movie_features = movie_features.drop_duplicates(subset=['movieId']).set_index('movieId')
        movie_features['high_rating'] = (movie_features['mean_rating'] > 4.0).astype(int)
        X = movie_features.drop(columns=['mean_rating', 'high_rating'])
        y = movie_features['high_rating']
        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf.fit(X, y)
        fig, ax = plt.subplots(figsize=(16, 8))
        plot_tree(clf, feature_names=X.columns, class_names=['Low', 'High'], filled=True, rounded=True, ax=ax)
        st.pyplot(fig)

    elif analysis_choice == "Correlation Heatmap":
        st.subheader("🔹 Correlation Heatmap of Genres vs Ratings")
        mlb = MultiLabelBinarizer()
        genre_matrix = mlb.fit_transform(movies['genres'])
        movie_features = pd.DataFrame(genre_matrix, columns=mlb.classes_)
        movie_features['mean_rating'] = df.groupby('movieId')['rating'].transform('mean')
        movie_features['movieId'] = df['movieId']
        movie_features = movie_features.drop_duplicates(subset=['movieId']).set_index('movieId')
        movie_features['high_rating'] = (movie_features['mean_rating'] > 4.0).astype(int)
        corr_matrix = movie_features.drop(columns='high_rating').corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix[['mean_rating']].sort_values(by='mean_rating', ascending=False), annot=True, cmap="coolwarm", ax=ax)
        ax.set_title("Correlation of Genres with Mean Rating")
        st.pyplot(fig)

    elif analysis_choice == "Top 10 Most Rated Movies":
        st.subheader("🏆 Top 10 Most Rated Movies")

        # Plotting horizontal bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        top_movies = df['title'].value_counts().head(10).sort_values(ascending=True)
        top_movies.plot(kind='barh', color='skyblue', ax=ax)
        ax.set_title("Top 10 Most Rated Movies")
        ax.set_xlabel("Number of Ratings")
        ax.set_ylabel("Movie Title")
        st.pyplot(fig)

        # Calculating Data Sparsity
        n_users = df['userId'].nunique()
        n_movies = df['movieId'].nunique()
        sparsity = 1 - len(df) / (n_users * n_movies)

        st.markdown("### 📉 Data Sparsity")
        st.write(f"**Number of unique users:** {n_users}")
        st.write(f"**Number of unique movies:** {n_movies}")
        st.write(f"**User-Item matrix sparsity:** {sparsity:.2%}")


