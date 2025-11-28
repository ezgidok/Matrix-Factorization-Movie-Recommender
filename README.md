# Matrix Factorization Movie Recommender

Bu proje, MovieLens `ml-latest-small` veri setini kullanarak **matrix factorization** tabanlı bir film tavsiye sistemi kurar.  
Amaç, kullanıcı–film etkileşim matrisini düşük boyutlu latent vektörlere ayırarak hem **puan tahmini (rating prediction)** hem de **öneri kalitesini (precision@k, recall@k, NDCG@k)** ölçmektir.

## Kullanılan Yöntem

- Kullanıcı ve filmler için:
  - `user_features`: `(num_users, num_latent_features)`
  - `movie_features`: `(num_movies, num_latent_features)`
- Bias terimleri:
  - `user_bias`, `movie_bias`, `global_bias`
- Tahmin formülü:

  \[
  \hat{r}_{u,i} = \mu + b_u + b_i + p_u^T q_i
  \]

- Optimizasyonlar:
  - Stochastic Gradient Descent (SGD)
  - L2 regularization (`lambda_val`)
  - Learning rate düşürme ve **early stopping** mantığı
- Negatif değerleri 0’a kırpma ile basit bir **non-negative factorization** yaklaşımı

## Dosyalar

- `rating.py` – Asıl eğitim ve değerlendirme script'i
  - Train/test split
  - Matrix factorization eğitimi
  - RMSE hesaplamaları
  - Precision@k, Recall@k, NDCG@k metrikleri
  - Loss grafiklerinin çizimi
- `deneme.py` / `tune.py` –  hyperparameter tuning script'leri
- `test_plot.png` – Eğitim/Test RMSE grafiği 
- `requirements.txt` – Gerekli Python paketleri

## Veri Seti

Proje, MovieLens `ml-latest-small` veri setini kullanır.


