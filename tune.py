import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

ratings_file = '/Users/ezgidok/Downloads/ml-latest-small/ratings.csv'
ratings_df = pd.read_csv(ratings_file)
# ratings_df = ratings_df.sample(n=100000, random_state=42)
ratings_df["rating"] = ratings_df['rating'].apply(lambda x: 1 if x>2 else 0)
train_df, test_df = train_test_split(ratings_df, test_size=0.2, random_state=42)

unique_users = ratings_df['userId'].unique()
unique_movies = ratings_df['movieId'].unique()
user_to_idx = {user: idx for idx, user in enumerate(sorted(unique_users))}
movie_to_idx = {movie: idx for idx, movie in enumerate(sorted(unique_movies))}
idx_to_user = {idx: user for user, idx in user_to_idx.items()}
idx_to_movie = {idx: movie for movie, idx in movie_to_idx.items()}

num_users = len(unique_users)
num_movies = len(unique_movies)


train_df['user_idx'] = train_df['userId'].map(user_to_idx)
train_df['movie_idx'] = train_df['movieId'].map(movie_to_idx)
test_df['user_idx'] = test_df['userId'].map(user_to_idx)
test_df['movie_idx'] = test_df['movieId'].map(movie_to_idx)

hyperparameter_grid = {
    'num_latent_features': [20, 50, 90],
    'lambda_val': [0.0, 0.05, 0.005]
}

learning_rate = 0.005
num_epochs = 100
batch_size = 1024
ealy_stopping_patience = 20

results = []
best_overall_rmse = float('inf')
best_model_history = None
best_params = None

def dcg_at_k(r, k):
    r = np.asarray(r, dtype=float)[:k]
    if r.size == 0 or np.sum(r) == 0:
        return 0.
    return np.sum(r / np.log2(np.arange(2, r.size + 2)))

def ndcg_at_k(r, k):
    idcg = dcg_at_k(sorted(r, reverse=True), k)
    if not idcg:
        return 0.
    return dcg_at_k(r, k) / idcg

def calculate_metrics_at_k(test_df, train_df, user_features, movie_features, user_to_idx, 
                           movie_to_idx, idx_to_movie, k=10, relevance_threshold=2.5):
    user_metrics = {'precision': [], 'recall': [], 'ndcg': []}
    unique_test_users = test_df['userId'].unique()
    
    for user_id in unique_test_users:
        u_idx = user_to_idx[user_id]

        
        user_test_movies = test_df[test_df['userId'] == user_id]
        user_train_movies = train_df[train_df['userId'] == user_id]
        rated_movie_ids_train = set(user_train_movies['movieId'].unique())
        
        user_predictions = (global_bias +
                    user_bias[u_idx] +
                    movie_bias +  
                    np.dot(user_features[u_idx], movie_features.T)) 
        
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

# Fine-tuning 

for num_latent_features in hyperparameter_grid['num_latent_features']:
    for lambda_val in hyperparameter_grid['lambda_val']:
        
        print(f"\n--- Yeni Deneme: num_latent_features={num_latent_features}, lambda_val={lambda_val} ---")
        np.random.seed(42)  

        user_features = np.random.normal(scale=0.1, size=(num_users, num_latent_features))
        movie_features = np.random.normal(scale=0.1, size=(num_movies, num_latent_features))
        user_bias = np.zeros(num_users)
        movie_bias = np.zeros(num_movies)
        global_bias = 0 #train_df['rating'].mean()
        
        train_loss_history = []
        test_loss_history = []
        
        patiance = 0
        best_loss = float("inf")
        current_learning_rate = learning_rate
        
        train_indices = np.arange(len(train_df))
        
        for epoch in range(num_epochs):
            np.random.shuffle(train_indices)
            
            for start in range(0, len(train_df), batch_size):
                batch_idx = train_indices[start:start+batch_size]
                batch = train_df.iloc[batch_idx]

                u_idx = batch['user_idx'].values
                m_idx = batch['movie_idx'].values
                actual = batch['rating'].values

                preds = (global_bias +
                         user_bias[u_idx] +
                         movie_bias[m_idx] +
                         np.sum(user_features[u_idx] * movie_features[m_idx], axis=1))

                errors = actual - preds
                
                user_bias[u_idx] += current_learning_rate * (errors - lambda_val * user_bias[u_idx]) 
                movie_bias[m_idx] += current_learning_rate * (errors - lambda_val * movie_bias[m_idx]) 

                user_grad = errors[:, np.newaxis] * movie_features[m_idx] - lambda_val * user_features[u_idx]
                movie_grad = errors[:, np.newaxis] * user_features[u_idx] - lambda_val * movie_features[m_idx]
                
                user_features[u_idx] += current_learning_rate * user_grad
                movie_features[m_idx] += current_learning_rate * movie_grad

                # Negatif değerleri 0'a sabitle
                user_bias[u_idx] = np.maximum(user_bias[u_idx], 0)
                movie_bias[m_idx] = np.maximum(movie_bias[m_idx], 0)
                user_features[u_idx] = np.maximum(user_features[u_idx], 0)
                movie_features[m_idx] = np.maximum(movie_features[m_idx], 0)

            train_preds = (global_bias +
                           user_bias[train_df['user_idx']] +
                           movie_bias[train_df['movie_idx']] +
                           np.sum(user_features[train_df['user_idx']] * movie_features[train_df['movie_idx']], axis=1))
            train_rmse = np.sqrt(mean_squared_error(train_df['rating'], train_preds))
            train_loss_history.append(train_rmse)

            test_preds = (global_bias +
                          user_bias[test_df['user_idx']] +
                          movie_bias[test_df['movie_idx']] +
                          np.sum(user_features[test_df['user_idx']] * movie_features[test_df['movie_idx']], axis=1))
            test_rmse = np.sqrt(mean_squared_error(test_df['rating'], test_preds))
            test_loss_history.append(test_rmse)

            if test_rmse < best_loss:
                best_loss = test_rmse
                patiance = 0
            else:
                patiance += 1
                if patiance > ealy_stopping_patience:
                    if current_learning_rate > 0.001:
                        current_learning_rate /= 2
                        patiance = 0
                        print(f"Epoch {epoch+1}: Öğrenme oranı {current_learning_rate} olarak güncellendi.")
                    else:
                        print(f"Epoch {epoch+1}: Erken durdurma tetiklendi.")
                        break

            print(f"Epoch {epoch+1}/{num_epochs} - Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}")

        avg_precision, avg_recall, avg_ndcg = calculate_metrics_at_k(test_df, train_df, user_features, movie_features, user_to_idx, 
                                                                     movie_to_idx, idx_to_movie, k=10, relevance_threshold=0.3)

        results.append({
            'num_latent_features': num_latent_features,
            'lambda_val': lambda_val,
            'test_rmse': best_loss,
            'precision': avg_precision,
            'recall': avg_recall,
            'ndcg': avg_ndcg
        })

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

def calculate_metrics_at_k(test_df, train_df, user_features, movie_features, user_to_idx, movie_to_idx, 
                           idx_to_movie, k=50, relevance_threshold=1):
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
                                                             movie_to_idx, idx_to_movie, k=10, relevance_threshold=1)

print(f"\nOrtalama Precision: {avg_precision:.4f}")
print(f"Ortalama Recall: {avg_recall:.4f}")
print(f"Ortalama NDCG: {avg_ndcg:.4f}")
        
if best_loss < best_overall_rmse:
    best_overall_rmse = best_loss
    best_model_history = (train_loss_history, test_loss_history)
    best_params = {'num_latent_features': num_latent_features, 'lambda_val': lambda_val}

print("\n--- Fine-Tuning Sonuçları ---")
results_df = pd.DataFrame(results)
print(results_df.sort_values(by='test_rmse', ascending=True))

print(f"\nEn iyi model parametreleri: {best_params}")
print(f"En iyi Test RMSE: {best_overall_rmse:.4f}")

if best_model_history:
    train_history, test_history = best_model_history
    plt.figure(figsize=(12, 5))
    plt.plot(range(1, len(train_history) + 1), train_history, marker='o', label=f"Eğitim RMSE (n_latent={best_params['num_latent_features']}, lambda={best_params['lambda_val']})")
    plt.plot(range(1, len(test_history) + 1), test_history, marker='o', label=f"Test RMSE (n_latent={best_params['num_latent_features']}, lambda={best_params['lambda_val']})")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.title("En İyi Modelin Eğitim ve Test RMSE Grafiği")
    plt.grid(True)
    plt.legend()
    plt.show()