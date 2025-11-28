import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt


ratings_file = '/Users/ezgidok/Downloads/ml-latest-small/ratings.csv'
movies_file = '/Users/ezgidok/Downloads/ml-latest-small/movies.csv'

ratings_df = pd.read_csv(ratings_file)
movies_df = pd.read_csv(movies_file)


ratings_df = ratings_df.sample(n=100000)

train_df, test_df = train_test_split(ratings_df, test_size=0.2, random_state=42)
print(f"Eğitim verisi boyutu: {train_df.shape}")
print(f"Test verisi boyutu: {test_df.shape}")

unique_users = ratings_df['userId'].unique()
unique_movies = ratings_df['movieId'].unique()
user_to_idx = {user: idx for idx, user in enumerate(sorted(unique_users))}
movie_to_idx = {movie: idx for idx, movie in enumerate(sorted(unique_movies))}
idx_to_user = {idx: user for user, idx in user_to_idx.items()}
idx_to_movie = {idx: movie for movie, idx in movie_to_idx.items()}

num_users = len(unique_users)
num_movies = len(unique_movies)

rating_matrix_dense_train = np.full((num_users, num_movies), np.nan)
for _, row in train_df.iterrows():
    u_idx = user_to_idx[row['userId']]
    m_idx = movie_to_idx[row['movieId']]
    rating_matrix_dense_train[u_idx, m_idx] = row['rating']

print(f"\nOluşturulan Kullanıcı-Film Matrisinin Boyutu: {rating_matrix_dense_train.shape}")

num_latent_features = 80
user_features = np.random.rand(num_users, num_latent_features)
movie_features = np.random.rand(num_movies, num_latent_features)

learning_rate = 0.005
num_epochs = 30


train_loss_history = []
test_loss_history = []

print(f"\n--- Matrix Factorization Eğitimi Başlıyor ({num_epochs} Epoch) ---")

known_ratings_df = train_df.copy()
known_ratings_df['user_idx'] = known_ratings_df['userId'].map(user_to_idx)
known_ratings_df['movie_idx'] = known_ratings_df['movieId'].map(movie_to_idx)


for epoch in range(num_epochs):
    for _, row in known_ratings_df.iterrows():
        u_idx = int(row['user_idx'])
        m_idx = int(row['movie_idx'])
        actual_rating = row['rating']
        
        predicted_rating = np.dot(user_features[u_idx, :], movie_features[m_idx, :])
        error = actual_rating - predicted_rating
        
        lambda_val = 0.01
        user_features[u_idx, :] += learning_rate * (error * movie_features[m_idx, :]
                                                     - lambda_val * user_features[u_idx, :])
                 ##hata oranıyla günceller
        movie_features[m_idx, :] += learning_rate * (error * user_features[u_idx, :]
                                                      - lambda_val * movie_features[m_idx, :])
    
    train_predictions = [np.dot(user_features[user_to_idx[row['userId']], :], movie_features[movie_to_idx[row['movieId']], :]) 
                         for _, row in train_df.iterrows()]
    actual_train_ratings = train_df['rating'].values
    train_rmse = np.sqrt(mean_squared_error(actual_train_ratings, train_predictions))
    train_loss_history.append(train_rmse)
    
    test_predictions_epoch = [np.dot(user_features[user_to_idx[row['userId']], :], movie_features[movie_to_idx[row['movieId']], :]) 
                              for _, row in test_df.iterrows()]
    actual_test_ratings_epoch = test_df['rating'].values
    test_rmse = np.sqrt(mean_squared_error(actual_test_ratings_epoch, test_predictions_epoch))
    test_loss_history.append(test_rmse)

    print(f"Epoch {epoch+1}/{num_epochs} - Eğitim RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}")

    final_test_predictions = [np.dot(user_features[user_to_idx[row['userId']], :], movie_features[movie_to_idx[row['movieId']], :]) 
                              for _, row in test_df.iterrows()]
    actual_test_ratings = test_df['rating'].values
    final_test_rmse = np.sqrt(mean_squared_error(actual_test_ratings, final_test_predictions))
    print(f"\nSon Test RMSE: {final_test_rmse:.4f}")



predicted_full_matrix = np.dot(user_features, movie_features.T)
predicted_full_matrix_clipped = np.clip(predicted_full_matrix, 0.5, 5.0)


def dcg_at_k(r, k):
    r = np.asarray(r, dtype=float)[:k]
    if r.size == 0 or np.sum(r) == 0:
        return 0.                   ##biri önerinin birisi gerçek filmlerin
    return np.sum(r / np.log2(np.arange(2, r.size + 2)))

def ndcg_at_k(r, k):
    idcg = dcg_at_k(sorted(r, reverse=True), k)
    if not idcg:
        return 0.
    return dcg_at_k(r, k) / idcg

def calculate_metrics_at_k(test_df, train_df, user_features, movie_features, user_to_idx, movie_to_idx, idx_to_movie, k=10, relevance_threshold=4.0):
    user_metrics = {'precision': [], 'recall': [], 'ndcg': []}
    unique_test_users = test_df['userId'].unique()
    
    for user_id in unique_test_users:
        u_idx = user_to_idx[user_id]
        
        user_test_movies = test_df[test_df['userId'] == user_id]
        user_train_movies = train_df[train_df['userId'] == user_id]
        rated_movie_ids_train = set(user_train_movies['movieId'].unique())
        
        user_predictions = np.dot(user_features[u_idx, :], movie_features.T)
        
        unrated_predictions = []
        for i in range(len(movie_features)):
            movie_id = idx_to_movie[i]
            if movie_id not in rated_movie_ids_train:
                unrated_predictions.append((movie_id, user_predictions[i]))

        top_k_recommendations = sorted(unrated_predictions, key=lambda x: x[1], reverse=True)[:k]
        recommended_movie_ids = {rec[0] for rec in top_k_recommendations}
        
        relevant_items = set(user_test_movies[user_test_movies['rating'] >= relevance_threshold]['movieId'].unique())
        
        true_positives = recommended_movie_ids.intersection(relevant_items)
        
        precision = len(true_positives) / k if k > 0 else 0
        recall = len(true_positives) / len(relevant_items) if len(relevant_items) > 0 else 0
        
        relevance_vector = [1 if movie_id in relevant_items else 0 for movie_id, _ in top_k_recommendations]
        ndcg = ndcg_at_k(relevance_vector, k)
        
        if len(user_test_movies) > 0:
            user_metrics['precision'].append(precision)
            user_metrics['recall'].append(recall)
            user_metrics['ndcg'].append(ndcg)
        
    avg_precision = np.mean(user_metrics['precision']) if user_metrics['precision'] else 0
    avg_recall = np.mean(user_metrics['recall']) if user_metrics['recall'] else 0
    avg_ndcg = np.mean(user_metrics['ndcg']) if user_metrics['ndcg'] else 0
    
    return avg_precision, avg_recall, avg_ndcg

avg_precision, avg_recall, avg_ndcg = calculate_metrics_at_k(test_df, train_df, user_features, movie_features, user_to_idx, 
                                                             movie_to_idx, idx_to_movie, k=10, relevance_threshold=2.5)

print(f"\nOrtalama Precision: {avg_precision:.4f}")
print(f"Ortalama Recall: {avg_recall:.4f}")
print(f"Ortalama NDCG: {avg_ndcg:.4f}")

print("\n--- NaN'ler yerine tahminler) ---")
# Orijinal NaN'lerin olduğu yerleri tahminlerle doldurduğumuz kısım
final_output_matrix = np.copy(rating_matrix_dense_train) 
for u in range(num_users):
    for i in range(num_movies):
        if np.isnan(final_output_matrix[u, i]): 
            final_output_matrix[u, i] = predicted_full_matrix_clipped[u, i] 

print(np.round(final_output_matrix[:5, :5], 2))


target_user_idx = user_to_idx[3] 

user_predictions = predicted_full_matrix_clipped[target_user_idx, :]

movies_rated_by_user = ratings_df[ratings_df['userId'] == idx_to_user[target_user_idx]]['movieId'].values
rated_movie_indices = [movie_to_idx[mid] for mid in movies_rated_by_user]

unrated_movies_predictions = []
for i in range(num_movies):
    if i not in rated_movie_indices:
        unrated_movies_predictions.append((idx_to_movie[i], user_predictions[i])) 

top_recommendations = sorted(unrated_movies_predictions, key=lambda x: x[1], reverse=True)[:10] # En iyi 10

print(f"\n--- Kullanıcı {idx_to_user[target_user_idx]} için En İyi 10 Film Önerisi ---")

movies_df_path = '/Users/ezgidok/Downloads/ml-latest-small/movies.csv' 
movies_df = pd.read_csv(movies_df_path)
movie_titles = movies_df.set_index('movieId')['title'].to_dict()

# metrics calculaltion and plotting like loss, recall, precision, ndcg
for movie_id, estimated_rating in top_recommendations:
    title = movie_titles.get(movie_id, f"Film ID: {movie_id}")
    print(f"{title} (Tahmini Puan: {estimated_rating:.2f})")


plt.figure(figsize=(15, 6))


plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), train_loss_history, marker='o', label='Eğitim Kaybı')
plt.plot(range(1, num_epochs + 1), test_loss_history, marker='o', label='Test Kaybı')
plt.title('Eğitim ve Test RMSE Değeri')
plt.xlabel('Epoch')
plt.ylabel('RMSE')
plt.grid(True)
plt.legend()
plt.show()
