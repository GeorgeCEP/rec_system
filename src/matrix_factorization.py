"""
Модель матричной факторизации на основе SVD (TruncatedSVD) и NMF
Простая и быстрая альтернатива LightFM для пет-проекта
"""
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import sqlite3
import pickle
import os
from scipy.sparse import csr_matrix, save_npz, load_npz
import gc  # Для освобождения памяти

def load_data_from_db(db_name='database/recommendation_system.db'):
    """Загрузка данных из базы"""
    conn = sqlite3.connect(db_name)
    reviews = pd.read_sql_query("SELECT * FROM reviews", conn)
    try:
        products = pd.read_sql_query("SELECT * FROM products", conn)
    except:
        products = pd.DataFrame()
    conn.close()
    return reviews, products

def filter_data_for_training(reviews, min_user_interactions=3, min_item_interactions=5):
    """
    Фильтрация данных для обучения модели
    
    Args:
        reviews: DataFrame с отзывами
        min_user_interactions: минимальное количество взаимодействий для пользователя
        min_item_interactions: минимальное количество взаимодействий для товара
    
    Returns:
        Отфильтрованный DataFrame
    """
    print(f"Filtering data for training (min_user={min_user_interactions}, min_item={min_item_interactions})...")
    print(f"Initial data: {len(reviews)} reviews, {reviews['reviewerID'].nunique()} users, {reviews['asin'].nunique()} items")
    
    # Фильтрация товаров
    item_counts = reviews['asin'].value_counts()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    reviews_filtered = reviews[reviews['asin'].isin(valid_items)].copy()
    print(f"After item filtering: {len(reviews_filtered)} reviews, {reviews_filtered['asin'].nunique()} items")
    
    # Фильтрация пользователей
    user_counts = reviews_filtered['reviewerID'].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    reviews_filtered = reviews_filtered[reviews_filtered['reviewerID'].isin(valid_users)].copy()
    print(f"After user filtering: {len(reviews_filtered)} reviews, {reviews_filtered['reviewerID'].nunique()} users")
    
    return reviews_filtered

def prepare_user_item_matrix(reviews, normalize=False, min_user_interactions=3, min_item_interactions=5, 
                             use_sparse=True, checkpoint_dir='checkpoints'):
    """
    Создание user-item матрицы с опциональной нормализацией и фильтрацией
    Оптимизировано для больших данных с использованием sparse матриц и чекпоинтов
    
    Args:
        reviews: DataFrame с отзывами
        normalize: применять ли нормализацию
        min_user_interactions: минимальное количество взаимодействий для пользователя
        min_item_interactions: минимальное количество взаимодействий для товара
        use_sparse: использовать sparse матрицы для экономии памяти
        checkpoint_dir: директория для сохранения чекпоинтов
    
    Returns:
        user_item_matrix: матрица (sparse или DataFrame)
        user_means: средние рейтинги пользователей (или None)
        user_id_to_idx: маппинг user_id -> индекс (или None)
        item_idx_to_id: маппинг индекс -> item_id (или None)
    """
    # Фильтрация данных перед созданием матрицы
    reviews_filtered = filter_data_for_training(reviews, min_user_interactions, min_item_interactions)
    
    # Сохраняем маппинги индексов сразу после фильтрации
    unique_users = sorted(reviews_filtered['reviewerID'].unique())
    unique_items = sorted(reviews_filtered['asin'].unique())
    user_id_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
    item_idx_to_id = {idx: item_id for idx, item_id in enumerate(unique_items)}
    
    # Сохраняем маппинги как чекпоинт
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(f'{checkpoint_dir}/user_id_to_idx.pkl', 'wb') as f:
        pickle.dump(user_id_to_idx, f)
    with open(f'{checkpoint_dir}/item_idx_to_id.pkl', 'wb') as f:
        pickle.dump(item_idx_to_id, f)
    print(f"Saved index mappings: {len(user_id_to_idx):,} users, {len(item_idx_to_id):,} items")
    
    print("Creating user-item matrix...")
    
    # Для больших данных создаем sparse матрицу напрямую, минуя pivot_table
    # Это избегает переполнения при создании dense матрицы
    n_users = len(unique_users)
    n_items = len(unique_items)
    estimated_size_gb = (n_users * n_items * 8) / (1024**3)  # float64 в байтах
    
    if use_sparse or estimated_size_gb > 1.0:  # Используем sparse если матрица > 1GB
        print(f"Creating sparse matrix directly (estimated dense size: {estimated_size_gb:.2f} GB)...")
        print(f"Matrix dimensions: {n_users:,} users × {n_items:,} items")
        
        # Создаем маппинги для индексов
        user_idx_map = {user_id: idx for idx, user_id in enumerate(unique_users)}
        item_idx_map = {item_id: idx for idx, item_id in enumerate(unique_items)}
        
        # Создаем sparse матрицу напрямую из данных (эффективный способ)
        print("Building sparse matrix from data...")
        
        # Обрабатываем дубликаты: если один пользователь оценил товар несколько раз, берем среднее
        print("Handling duplicate user-item pairs (taking average rating)...")
        reviews_aggregated = reviews_filtered.groupby(['reviewerID', 'asin'])['overall'].mean().reset_index()
        print(f"After handling duplicates: {len(reviews_aggregated):,} unique user-item pairs")
        
        # Получаем индексы для всех записей
        reviews_aggregated['user_idx'] = reviews_aggregated['reviewerID'].map(user_idx_map)
        reviews_aggregated['item_idx'] = reviews_aggregated['asin'].map(item_idx_map)
        
        # Удаляем записи с NaN индексами (если есть несоответствия)
        reviews_aggregated = reviews_aggregated.dropna(subset=['user_idx', 'item_idx'])
        
        # Создаем COO матрицу напрямую (эффективнее чем итерация)
        from scipy.sparse import coo_matrix
        user_item_matrix = coo_matrix(
            (reviews_aggregated['overall'].values.astype(np.float32), 
             (reviews_aggregated['user_idx'].values.astype(int), 
              reviews_aggregated['item_idx'].values.astype(int))),
            shape=(n_users, n_items),
            dtype=np.float32  # Используем float32 для экономии
        )
        
        # Конвертируем в CSR для дальнейшей работы
        user_item_matrix = user_item_matrix.tocsr()
        
        # Освобождаем память
        del reviews_filtered, reviews_aggregated
        gc.collect()
        
        nnz = user_item_matrix.nnz
        total = n_users * n_items
        sparsity = 1 - (nnz / total)
        print(f"Sparse matrix created: {user_item_matrix.shape}, non-zero: {nnz:,}, sparsity: {sparsity:.4f}")
    else:
        # Для небольших данных используем обычный pivot_table
        print("Creating dense matrix (small dataset)...")
        user_item_matrix_dense = reviews_filtered.pivot_table(
            index='reviewerID',
            columns='asin',
            values='overall',
            fill_value=0
        )
        print(f"Matrix size (dense): {user_item_matrix_dense.shape}")
        
        if use_sparse:
            user_item_matrix = csr_matrix(user_item_matrix_dense.values.astype(np.float32))
            del user_item_matrix_dense
            gc.collect()
        else:
            user_item_matrix = user_item_matrix_dense
            sparsity = (user_item_matrix == 0).sum().sum() / (user_item_matrix.shape[0] * user_item_matrix.shape[1])
            print(f"Sparsity: {sparsity:.4f}")
    
    user_means = None
    if normalize:
        # Нормализация: вычитание среднего рейтинга пользователя
        print("Normalizing ratings (user-centered)...")
        
        # Эффективное вычисление средних без создания полной копии матрицы
        if use_sparse:
            # Для sparse матриц вычисляем средние более эффективно
            user_means = np.array(user_item_matrix.mean(axis=1)).flatten()
        else:
            # Для dense матриц используем старый метод
            user_means = user_item_matrix.replace(0, np.nan).mean(axis=1).fillna(0)
        
        # Нормализация: вычитаем среднее
        if use_sparse:
            # Для sparse матрицы используем эффективный способ вычитания среднего
            # Вычитаем среднее для каждой строки через COO формат
            user_item_matrix = user_item_matrix.tocoo()  # Конвертируем в COO для эффективной модификации
            row_means = user_means[user_item_matrix.row]
            # Вычитаем среднее из ненулевых элементов
            user_item_matrix.data = user_item_matrix.data - row_means
            # Конвертируем обратно в CSR для дальнейшей работы
            user_item_matrix = user_item_matrix.tocsr()
            user_item_matrix.eliminate_zeros()  # Удаляем нули, которые могли появиться
            print(f"Normalized sparse matrix: {user_item_matrix.nnz:,} non-zero elements")
        else:
            user_item_matrix = user_item_matrix.sub(user_means, axis=0)
            user_item_matrix = user_item_matrix.fillna(0)
        
        print(f"Normalization completed. User rating means: min={user_means.min():.2f}, max={user_means.max():.2f}, avg={user_means.mean():.2f}")
        
        # Сохраняем user_means как чекпоинт
        os.makedirs(checkpoint_dir, exist_ok=True)
        np.save(f'{checkpoint_dir}/user_means.npy', user_means)
        print(f"Saved user_means checkpoint to {checkpoint_dir}/user_means.npy")
    
    # Сохраняем матрицу как чекпоинт
    if use_sparse:
        os.makedirs(checkpoint_dir, exist_ok=True)
        save_npz(f'{checkpoint_dir}/user_item_matrix.npz', user_item_matrix)
        print(f"Saved matrix checkpoint to {checkpoint_dir}/user_item_matrix.npz")
    
    return user_item_matrix, user_means, user_id_to_idx, item_idx_to_id

def train_svd_model(user_item_matrix, n_components=150, n_iter=10, random_state=42, 
                   checkpoint_dir='checkpoints'):
    """
    Обучение модели SVD с улучшенными параметрами для больших данных
    С поддержкой чекпоинтов для сохранения промежуточных результатов
    
    Args:
        user_item_matrix: матрица пользователь-товар (может быть sparse)
        n_components: количество компонентов (увеличено для лучшей точности)
        n_iter: количество итераций (увеличено для лучшей сходимости)
        random_state: seed для воспроизводимости
        checkpoint_dir: директория для сохранения чекпоинтов
    """
    print(f"Training SVD model with {n_components} components, {n_iter} iterations...")
    
    # Проверяем, есть ли уже обученная модель в чекпоинтах
    checkpoint_file = f'{checkpoint_dir}/svd_model_checkpoint.pkl'
    if os.path.exists(checkpoint_file):
        print(f"Loading checkpoint from {checkpoint_file}...")
        try:
            with open(checkpoint_file, 'rb') as f:
                checkpoint_data = pickle.load(f)
                if (checkpoint_data.get('n_components') == n_components and 
                    checkpoint_data.get('n_iter') == n_iter):
                    print("Checkpoint found with matching parameters. Loading...")
                    return checkpoint_data['svd'], checkpoint_data['user_factors'], checkpoint_data['item_factors']
        except Exception as e:
            print(f"Error loading checkpoint: {e}. Training from scratch...")
    
    # Обучение SVD на исходной матрице user-item
    # Увеличиваем n_iter для лучшей сходимости на больших данных
    # Используем 'randomized' алгоритм для эффективной работы с большими матрицами
    svd = TruncatedSVD(
        n_components=n_components, 
        n_iter=n_iter,  # Увеличено для больших данных
        random_state=random_state,
        algorithm='randomized'  # Эффективен для больших разреженных матриц
    )
    
    print("  Fitting SVD (this may take a moment for large datasets)...")
    user_factors = svd.fit_transform(user_item_matrix)
    
    # Освобождаем память после fit_transform
    gc.collect()
    
    # Получаем item_factors через компоненты SVD
    item_factors = svd.components_.T  # (n_items, n_components)
    
    explained_var = svd.explained_variance_ratio_.sum()
    print(f"Training completed!")
    print(f"Explained variance: {explained_var:.4f} ({explained_var*100:.2f}%)")
    
    # Сохраняем чекпоинт
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_data = {
        'svd': svd,
        'user_factors': user_factors,
        'item_factors': item_factors,
        'n_components': n_components,
        'n_iter': n_iter
    }
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    print(f"Saved checkpoint to {checkpoint_file}")
    
    # Сохраняем факторы отдельно для экономии памяти при загрузке
    np.save(f'{checkpoint_dir}/user_factors.npy', user_factors)
    np.save(f'{checkpoint_dir}/item_factors.npy', item_factors)
    print(f"Saved factors to {checkpoint_dir}/user_factors.npy and item_factors.npy")
    
    return svd, user_factors, item_factors

def train_nmf_model(user_item_matrix, n_components=100, max_iter=200, random_state=42):
    """Обучение модели NMF (итеративная, с эпохами)"""
    print(f"Training NMF model with {n_components} components, max_iter={max_iter}...")
    
    # NMF требует неотрицательные значения, поэтому сдвигаем матрицу
    # Находим минимальное значение и сдвигаем все значения
    min_val = user_item_matrix.min().min()
    if min_val < 0:
        shift = abs(min_val) + 0.1
        user_item_matrix_shifted = user_item_matrix + shift
    else:
        shift = 0
        user_item_matrix_shifted = user_item_matrix + 0.1  # Небольшой сдвиг для избежания нулей
    
    # Преобразуем в sparse matrix для эффективности
    matrix_sparse = csr_matrix(user_item_matrix_shifted.values)
    
    # Обучение NMF
    nmf = NMF(
        n_components=n_components,
        max_iter=max_iter,
        random_state=random_state,
        verbose=1,
        alpha=0.01  # Регуляризация
    )
    
    print("  Fitting NMF (iterative training)...")
    user_factors = nmf.fit_transform(matrix_sparse)
    item_factors = nmf.components_.T
    
    # Восстанавливаем сдвиг
    reconstruction = np.dot(user_factors, item_factors.T)
    if shift > 0:
        reconstruction = reconstruction - shift
    
    print(f"Training completed after {nmf.n_iter_} iterations!")
    print(f"Reconstruction error: {nmf.reconstruction_err_:.4f}")
    
    return nmf, user_factors, item_factors, shift

def predict_ratings(user_item_matrix, model, user_factors, item_factors, user_means=None, 
                   model_type='svd', shift=0, batch_size=10000, checkpoint_dir='checkpoints'):
    """
    Предсказание рейтингов для всех пользователей с ограничением диапазона
    Обработка по батчам для экономии памяти
    
    Args:
        user_item_matrix: матрица пользователь-товар (может быть sparse)
        model: обученная модель
        user_factors: факторы пользователей
        item_factors: факторы товаров
        user_means: средние рейтинги пользователей
        model_type: тип модели ('svd' или 'nmf')
        shift: сдвиг для NMF
        batch_size: размер батча для обработки
        checkpoint_dir: директория для чекпоинтов
    """
    print("Predicting ratings...")
    
    n_users = user_factors.shape[0]
    n_items = item_factors.shape[0]
    
    # Проверяем, есть ли уже предсказания в чекпоинтах
    predictions_file = f'{checkpoint_dir}/predictions.npy'
    if os.path.exists(predictions_file):
        print(f"Loading predictions from checkpoint...")
        predictions = np.load(predictions_file)
    else:
        # Предсказания = user_factors @ item_factors.T
        # Обрабатываем по батчам для экономии памяти
        print(f"Computing predictions in batches (batch_size={batch_size})...")
        predictions = np.zeros((n_users, n_items), dtype=np.float32)  # Используем float32 для экономии
        
        for i in range(0, n_users, batch_size):
            end_idx = min(i + batch_size, n_users)
            batch_user_factors = user_factors[i:end_idx]
            predictions[i:end_idx] = np.dot(batch_user_factors, item_factors.T).astype(np.float32)
            
            if (i // batch_size) % 10 == 0:
                print(f"  Processed {end_idx}/{n_users} users ({end_idx/n_users*100:.1f}%)")
        
        # Сохраняем предсказания как чекпоинт
        os.makedirs(checkpoint_dir, exist_ok=True)
        np.save(predictions_file, predictions)
        print(f"Saved predictions checkpoint to {predictions_file}")
    
    # Для NMF убираем сдвиг
    if model_type == 'nmf' and shift > 0:
        predictions = predictions - shift
    
    # Если была нормализация, возвращаем к исходной шкале
    if user_means is not None:
        if isinstance(user_means, pd.Series):
            user_means = user_means.values
        predictions = predictions + user_means.reshape(-1, 1)
    
    # Ограничиваем диапазон [1, 5]
    predictions = np.clip(predictions, 1.0, 5.0)
    
    # Преобразуем обратно в DataFrame (только если нужно)
    # Для больших матриц можем не создавать DataFrame, а работать с numpy массивами
    if isinstance(user_item_matrix, pd.DataFrame):
        predictions_df = pd.DataFrame(
            predictions,
            index=user_item_matrix.index,
            columns=user_item_matrix.columns
        )
        print(f"Predictions range: [{predictions_df.values.min():.2f}, {predictions_df.values.max():.2f}]")
    else:
        # Для sparse матриц сохраняем только индексы
        predictions_df = predictions  # Оставляем как numpy array
        print(f"Predictions range: [{predictions.min():.2f}, {predictions.max():.2f}]")
    
    return predictions_df

def get_recommendations(user_id, predictions_df, user_item_matrix, n_recommendations=10, user_id_to_idx=None, item_idx_to_id=None):
    """
    Получение рекомендаций для пользователя
    Работает со sparse матрицами и numpy массивами
    """
    # Определяем тип данных
    is_sparse = hasattr(user_item_matrix, 'nnz')
    is_dataframe = isinstance(user_item_matrix, pd.DataFrame)
    is_numpy_pred = isinstance(predictions_df, np.ndarray)
    
    # Получаем индекс пользователя
    if is_sparse or is_numpy_pred:
        # Для sparse/numpy нужен маппинг ID -> индекс
        if user_id_to_idx is None:
            # Пробуем найти в модели
            return None
        user_idx = user_id_to_idx.get(user_id)
        if user_idx is None:
            return None
        
        # Получаем предсказания
        user_predictions = predictions_df[user_idx, :]
        
        # Получаем уже оцененные товары
        user_rated = user_item_matrix[user_idx, :].toarray().flatten() if is_sparse else user_item_matrix[user_idx, :]
        
        # Исключаем уже оцененные
        user_predictions = user_predictions.copy()
        user_predictions[user_rated > 0] = -1
        
        # Сортируем и берем топ-N
        top_indices = np.argsort(user_predictions)[-n_recommendations:][::-1]
        top_scores = user_predictions[top_indices]
        
        # Фильтруем положительные и конвертируем индексы в ID
        positive_mask = top_scores > 0
        if item_idx_to_id is not None:
            recommendations = {item_idx_to_id[idx]: score for idx, score in zip(top_indices[positive_mask], top_scores[positive_mask])}
        else:
            recommendations = {idx: score for idx, score in zip(top_indices[positive_mask], top_scores[positive_mask])}
        
        return recommendations if recommendations else None
    else:
        # Для DataFrame работаем как раньше
        if user_id not in predictions_df.index:
            return None
        
        user_predictions = predictions_df.loc[user_id]
        user_rated = user_item_matrix.loc[user_id]
        user_predictions[user_rated > 0] = -1
        recommendations = user_predictions.sort_values(ascending=False).head(n_recommendations)
        return recommendations[recommendations > 0].to_dict()

def evaluate_model(user_item_matrix, predictions_df, test_size=0.2):
    """
    Оценка модели
    Работает со sparse матрицами и numpy массивами
    """
    print("Evaluating model...")
    
    # Определяем тип матрицы
    is_sparse = hasattr(user_item_matrix, 'nnz')
    is_dataframe = isinstance(user_item_matrix, pd.DataFrame)
    
    # Выбираем тестовых пользователей
    if is_sparse:
        n_users = user_item_matrix.shape[0]
        test_indices = np.random.choice(n_users, size=min(100, int(n_users * test_size)), replace=False)
    elif is_dataframe:
        test_users = user_item_matrix.sample(frac=test_size, random_state=42).index[:100]
        test_indices = test_users
    else:
        n_users = user_item_matrix.shape[0]
        test_indices = np.random.choice(n_users, size=min(100, int(n_users * test_size)), replace=False)
    
    errors = []
    for idx in test_indices:
        if is_sparse:
            user_actual = user_item_matrix[idx, :].toarray().flatten()
            user_pred = predictions_df[idx, :] if isinstance(predictions_df, np.ndarray) else predictions_df.iloc[idx].values
        elif is_dataframe:
            user_id = user_item_matrix.index[idx] if isinstance(idx, int) else idx
            user_actual = user_item_matrix.loc[user_id].values
            user_pred = predictions_df.loc[user_id].values if isinstance(predictions_df, pd.DataFrame) else predictions_df[idx, :]
        else:
            user_actual = user_item_matrix[idx, :]
            user_pred = predictions_df[idx, :]
        
        # Берем только реальные оценки (> 0)
        mask = user_actual > 0
        if mask.sum() > 0:
            actual = user_actual[mask]
            pred = user_pred[mask]
            mse = ((actual - pred) ** 2).mean()
            errors.append(mse)
    
    if errors:
        rmse = np.sqrt(np.mean(errors))
        print(f"RMSE: {rmse:.4f}")
        return {'rmse': rmse}
    else:
        return {'rmse': 0.0}

def load_model_with_checkpoints(model_file='models/svd_model.pkl'):
    """
    Загрузка модели с автоматической загрузкой данных из чекпоинтов
    """
    with open(model_file, 'rb') as f:
        model_data = pickle.load(f)
    
    checkpoint_dir = model_data.get('checkpoint_dir', 'checkpoints')
    
    # Загружаем факторы из чекпоинтов
    if os.path.exists(f'{checkpoint_dir}/user_factors.npy'):
        print(f"Loading user_factors from checkpoint...")
        model_data['user_factors'] = np.load(f'{checkpoint_dir}/user_factors.npy')
    
    if os.path.exists(f'{checkpoint_dir}/item_factors.npy'):
        print(f"Loading item_factors from checkpoint...")
        model_data['item_factors'] = np.load(f'{checkpoint_dir}/item_factors.npy')
    
    # Загружаем матрицу из чекпоинта
    if os.path.exists(f'{checkpoint_dir}/user_item_matrix.npz'):
        print(f"Loading user_item_matrix from checkpoint...")
        model_data['user_item_matrix'] = load_npz(f'{checkpoint_dir}/user_item_matrix.npz')
    
    # Загружаем предсказания из чекпоинта
    if os.path.exists(f'{checkpoint_dir}/predictions.npy'):
        print(f"Loading predictions from checkpoint...")
        model_data['predictions'] = np.load(f'{checkpoint_dir}/predictions.npy')
    
    return model_data

def train_and_save_model(n_components=150, normalize=True, use_nmf=False, max_iter=200, 
                        min_user_interactions=3, min_item_interactions=5, checkpoint_dir='checkpoints'):
    """
    Обучение и сохранение модели с улучшениями
    С поддержкой чекпоинтов для экономии памяти
    """
    print("=" * 50)
    if use_nmf:
        print("TRAINING MATRIX FACTORIZATION MODEL (NMF - Iterative)")
    else:
        print("TRAINING MATRIX FACTORIZATION MODEL (SVD - Improved)")
    print("=" * 50)
    
    # Проверяем, есть ли уже подготовленная матрица в чекпоинтах
    matrix_checkpoint = f'{checkpoint_dir}/user_item_matrix.npz'
    user_means_checkpoint = f'{checkpoint_dir}/user_means.npy'
    
    if os.path.exists(matrix_checkpoint) and normalize == True:
        print(f"Loading matrix from checkpoint: {matrix_checkpoint}")
        user_item_matrix = load_npz(matrix_checkpoint)
        if os.path.exists(user_means_checkpoint):
            user_means = np.load(user_means_checkpoint)
            print(f"Loaded user_means from checkpoint")
        else:
            user_means = None
        
        # Загружаем маппинги
        user_id_to_idx = None
        item_idx_to_id = None
        if os.path.exists(f'{checkpoint_dir}/user_id_to_idx.pkl'):
            with open(f'{checkpoint_dir}/user_id_to_idx.pkl', 'rb') as f:
                user_id_to_idx = pickle.load(f)
            with open(f'{checkpoint_dir}/item_idx_to_id.pkl', 'rb') as f:
                item_idx_to_id = pickle.load(f)
            print(f"Loaded index mappings: {len(user_id_to_idx):,} users, {len(item_idx_to_id):,} items")
        
        print(f"Matrix loaded: {user_item_matrix.shape}")
    else:
        # Загрузка данных
        reviews, products = load_data_from_db()
        print(f"Loaded {len(reviews)} reviews")
        
        # Подготовка матрицы с нормализацией и фильтрацией
        result = prepare_user_item_matrix(
            reviews, 
            normalize=normalize,
            min_user_interactions=min_user_interactions,
            min_item_interactions=min_item_interactions,
            use_sparse=True,  # Используем sparse для экономии памяти
            checkpoint_dir=checkpoint_dir
        )
        user_item_matrix, user_means, user_id_to_idx, item_idx_to_id = result
        
        # Освобождаем память
        del reviews, products
        gc.collect()
    
    # Обучение модели
    if use_nmf:
        model, user_factors, item_factors, shift = train_nmf_model(
            user_item_matrix, 
            n_components=n_components,
            max_iter=max_iter
        )
        model_type = 'nmf'
    else:
        model, user_factors, item_factors = train_svd_model(
            user_item_matrix, 
            n_components=n_components,
            n_iter=10,  # Увеличено для лучшей сходимости на больших данных
            checkpoint_dir=checkpoint_dir
        )
        model_type = 'svd'
        shift = 0
    
    # Освобождаем память после обучения
    gc.collect()
    
    # Предсказания с ограничением диапазона
    predictions_df = predict_ratings(
        user_item_matrix, 
        model, 
        user_factors, 
        item_factors,
        user_means=user_means,
        model_type=model_type,
        shift=shift,
        batch_size=10000,  # Обработка по 10k пользователей за раз
        checkpoint_dir=checkpoint_dir
    )
    
    # Оценка
    metrics = evaluate_model(user_item_matrix, predictions_df)
    
    # Сохранение модели
    os.makedirs('models', exist_ok=True)
    
    # Загружаем маппинги из чекпоинтов (уже сохранены в prepare_user_item_matrix)
    user_id_to_idx = None
    item_idx_to_id = None
    if os.path.exists(f'{checkpoint_dir}/user_id_to_idx.pkl'):
        with open(f'{checkpoint_dir}/user_id_to_idx.pkl', 'rb') as f:
            user_id_to_idx = pickle.load(f)
        with open(f'{checkpoint_dir}/item_idx_to_id.pkl', 'rb') as f:
            item_idx_to_id = pickle.load(f)
        print(f"Loaded index mappings from checkpoints")
    
    # Для больших моделей сохраняем только ссылки на чекпоинты, а не полные данные
    model_data = {
        'model': model,
        'model_type': model_type,
        'user_factors': None,  # Не сохраняем в памяти, загружаем из чекпоинта при необходимости
        'item_factors': None,
        'user_item_matrix': None,  # Не сохраняем в памяти
        'user_means': user_means,
        'predictions': None,  # Не сохраняем в памяти, загружаем из чекпоинта при необходимости
        'shift': shift,
        'normalize': normalize,
        'n_components': n_components,
        'checkpoint_dir': checkpoint_dir,  # Путь к чекпоинтам
        'matrix_shape': user_item_matrix.shape,  # Сохраняем размер для восстановления
        'user_id_to_idx': user_id_to_idx,  # Маппинг для рекомендаций
        'item_idx_to_id': item_idx_to_id  # Маппинг для рекомендаций
    }
    
    # Для обратной совместимости сохраняем как 'svd' ключ
    if model_type == 'svd':
        model_data['svd'] = model
    
    with open('models/svd_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\n[OK] Model saved to models/svd_model.pkl")
    print(f"Note: Large matrices and factors are stored in {checkpoint_dir}/")
    print(f"Metrics: {metrics}")
    
    # Пример рекомендаций (только для DataFrame, не для sparse)
    if isinstance(user_item_matrix, pd.DataFrame):
        sample_user = user_item_matrix.index[0]
        recommendations = get_recommendations(sample_user, predictions_df, user_item_matrix, n_recommendations=5)
        if recommendations is not None:
            print(f"\nExample recommendations for user {sample_user}:")
            if isinstance(recommendations, dict):
                for item, score in recommendations.items():
                    print(f"  Product {item}: predicted_rating = {score:.2f}")
            else:
                for item, score in recommendations.items():
                    print(f"  Product {item}: predicted_rating = {score:.2f}")
    
    return model_data, metrics

def retrain_with_new_data(model_file='models/svd_model.pkl', db_name='database/recommendation_system.db',
                          min_user_interactions=3, min_item_interactions=5, checkpoint_dir='checkpoints'):
    """
    Дообучение модели на новых данных с улучшенной фильтрацией
    
    Args:
        model_file: путь к файлу модели
        db_name: путь к базе данных
        min_user_interactions: минимальное количество взаимодействий для пользователя (строже для больших данных)
        min_item_interactions: минимальное количество взаимодействий для товара
    """
    print("=" * 50)
    print("RETRAINING MODEL WITH NEW DATA")
    print("=" * 50)
    
    # Загрузка существующей модели
    try:
        with open(model_file, 'rb') as f:
            old_model_data = pickle.load(f)
    except FileNotFoundError:
        print(f"Model {model_file} not found. Training new model instead.")
        return train_and_save_model()
    
    print("Loaded existing model")
    old_model_type = old_model_data.get('model_type', 'svd')
    old_n_components = old_model_data.get('n_components', 150)  # Обновлено значение по умолчанию
    old_normalize = old_model_data.get('normalize', True)
    
    # Загрузка всех данных (старых + новых)
    reviews, products = load_data_from_db(db_name)
    print(f"Loaded {len(reviews)} total reviews (including new data)")
    print(f"  Users: {reviews['reviewerID'].nunique():,}")
    print(f"  Items: {reviews['asin'].nunique():,}")
    
    # Подготовка матрицы с фильтрацией (более строгой для больших данных)
    print(f"\nApplying stricter filtering for retraining:")
    print(f"  Min user interactions: {min_user_interactions}")
    print(f"  Min item interactions: {min_item_interactions}")
    
    # Очищаем старые чекпоинты для переобучения
    if os.path.exists(checkpoint_dir):
        import shutil
        shutil.rmtree(checkpoint_dir)
        print(f"Cleared old checkpoints in {checkpoint_dir}")
    
    user_item_matrix, user_means, user_id_to_idx, item_idx_to_id = prepare_user_item_matrix(
        reviews, 
        normalize=old_normalize,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
        use_sparse=True,  # Используем sparse для экономии памяти
        checkpoint_dir=checkpoint_dir
    )
    
    # Освобождаем память
    del reviews, products
    gc.collect()
    
    print(f"Retraining {old_model_type.upper()} model with {old_n_components} components...")
    
    # Переобучение на всех данных
    if old_model_type == 'nmf':
        model, user_factors, item_factors, shift = train_nmf_model(
            user_item_matrix,
            n_components=old_n_components,
            max_iter=200
        )
    else:
        model, user_factors, item_factors = train_svd_model(
            user_item_matrix,
            n_components=old_n_components,
            n_iter=10,  # Увеличено для больших данных
            checkpoint_dir=checkpoint_dir
        )
        shift = 0
    
    # Освобождаем память после обучения
    gc.collect()
    
    # Предсказания
    predictions_df = predict_ratings(
        user_item_matrix,
        model,
        user_factors,
        item_factors,
        user_means=user_means,
        model_type=old_model_type,
        shift=shift,
        batch_size=10000,  # Обработка по 10k пользователей за раз
        checkpoint_dir=checkpoint_dir
    )
    
    # Оценка
    metrics = evaluate_model(user_item_matrix, predictions_df)
    
    # Маппинги уже сохранены в prepare_user_item_matrix, загружаем их
    if os.path.exists(f'{checkpoint_dir}/user_id_to_idx.pkl'):
        with open(f'{checkpoint_dir}/user_id_to_idx.pkl', 'rb') as f:
            user_id_to_idx = pickle.load(f)
        with open(f'{checkpoint_dir}/item_idx_to_id.pkl', 'rb') as f:
            item_idx_to_id = pickle.load(f)
    else:
        user_id_to_idx = None
        item_idx_to_id = None
    
    # Сохранение обновленной модели
    model_data = {
        'model': model,
        'model_type': old_model_type,
        'user_factors': None,  # Не сохраняем в памяти
        'item_factors': None,
        'user_item_matrix': None,  # Не сохраняем в памяти
        'user_means': user_means,
        'predictions': None,  # Не сохраняем в памяти
        'shift': shift,
        'normalize': old_normalize,
        'n_components': old_n_components,
        'checkpoint_dir': checkpoint_dir,
        'matrix_shape': user_item_matrix.shape,
        'user_id_to_idx': user_id_to_idx,
        'item_idx_to_id': item_idx_to_id
    }
    
    if old_model_type == 'svd':
        model_data['svd'] = model
    
    with open(model_file, 'wb') as f:
        pickle.dump(model_data, f)
    
    print("\n[OK] Model retrained and saved!")
    print(f"New metrics: {metrics}")
    
    return model_data, metrics

if __name__ == "__main__":
    # Улучшенные параметры по умолчанию для больших данных
    train_and_save_model(
        n_components=150,  # Увеличено для лучшей точности на больших данных
        normalize=True,    # Включена нормализация
        use_nmf=False,     # Использовать SVD (для NMF установите True)
        max_iter=200,      # Для NMF
        min_user_interactions=3,
        min_item_interactions=5
    )

