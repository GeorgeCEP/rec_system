import pandas as pd
import numpy as np
import pickle
import sqlite3
import os
from src.baseline_models import average_rating_model, similar_users_model, similar_items_model, load_data_from_db
from src.matrix_factorization import load_data_from_db as load_mf_data

def evaluate_baseline_models(df, test_users, test_items):
    """Оценка базовых моделей"""
    print("=" * 50)
    print("EVALUATING BASELINE MODELS")
    print("=" * 50)
    
    results = {}
    
    # Модель среднего рейтинга
    avg_ratings = average_rating_model(df)
    top_items = set(avg_ratings.head(100).index)
    
    # Простая метрика покрытия
    coverage = len(top_items) / df['asin'].nunique()
    results['average_rating'] = {'coverage': coverage}
    print(f"Average Rating Model - Coverage: {coverage:.4f}")
    
    return results

def evaluate_svd_model(model_file='models/svd_model.pkl', db_name='database/recommendation_system.db', k=10):
    """Оценка SVD модели с метриками precision@k, recall@k, RMSE"""
    print("=" * 50)
    print("EVALUATING SVD MODEL")
    print("=" * 50)
    
    try:
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        
        # Поддержка новой и старой структуры модели
        model = model_data.get('model') or model_data.get('svd')
        model_type = model_data.get('model_type', 'svd')
        
        # Загружаем данные из чекпоинтов если нужно
        checkpoint_dir = model_data.get('checkpoint_dir', 'checkpoints')
        if model_data.get('predictions') is None and os.path.exists(f'{checkpoint_dir}/predictions.npy'):
            print("Loading predictions from checkpoint...")
            predictions_df = np.load(f'{checkpoint_dir}/predictions.npy')
        else:
            predictions_df = model_data.get('predictions')
        
        if model_data.get('user_item_matrix') is None and os.path.exists(f'{checkpoint_dir}/user_item_matrix.npz'):
            print("Loading user_item_matrix from checkpoint...")
            from scipy.sparse import load_npz
            user_item_matrix = load_npz(f'{checkpoint_dir}/user_item_matrix.npz')
        else:
            user_item_matrix = model_data.get('user_item_matrix')
        
        print(f"Model loaded (type: {model_type})")
        print(f"Matrix size: {user_item_matrix.shape}")
        print(f"Components: {model_data.get('n_components', 'unknown')}")
        print(f"Normalized: {model_data.get('normalize', False)}")
        
        # Вычисление метрик
        reviews, _ = load_mf_data(db_name)
        
        # Precision@k и Recall@k
        precisions = []
        recalls = []
        rmse_values = []
        
        # Определяем тип данных и выбираем тестовых пользователей
        is_sparse = hasattr(user_item_matrix, 'nnz')
        is_dataframe = isinstance(user_item_matrix, pd.DataFrame)
        
        if is_sparse:
            n_users = user_item_matrix.shape[0]
            n_test = min(500, n_users)
            test_indices = np.random.choice(n_users, size=n_test, replace=False)
        elif is_dataframe:
            test_users = user_item_matrix.sample(min(500, len(user_item_matrix)), random_state=42).index
            test_indices = test_users
        else:
            n_users = user_item_matrix.shape[0]
            n_test = min(500, n_users)
            test_indices = np.random.choice(n_users, size=n_test, replace=False)
        
        for idx in test_indices:
            # Получаем фактические и предсказанные значения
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
            
            # Реальные оценки (> 0)
            actual_mask = user_actual > 0
            if isinstance(user_actual, pd.Series):
                actual_items = set(user_actual[actual_mask].index)
            else:
                actual_items = set(np.where(actual_mask)[0])
            
            if len(actual_items) == 0:
                continue
            
            # Топ-k предсказанных
            if isinstance(user_pred, pd.Series):
                top_k_items = set(user_pred.nlargest(k).index)
            else:
                top_k_indices = np.argsort(user_pred)[-k:][::-1]
                top_k_items = set(top_k_indices)
            
            # Precision@k
            if len(top_k_items) > 0:
                precision = len(actual_items & top_k_items) / len(top_k_items)
                precisions.append(precision)
            
            # Recall@k
            recall = len(actual_items & top_k_items) / len(actual_items)
            recalls.append(recall)
            
            # RMSE для реальных оценок
            mask = user_actual > 0
            if isinstance(mask, pd.Series):
                mask = mask.values
            if mask.sum() > 0:
                actual = user_actual[mask] if isinstance(user_actual, np.ndarray) else user_actual[mask].values
                pred = user_pred[mask] if isinstance(user_pred, np.ndarray) else user_pred[mask].values
                mse = ((actual - pred) ** 2).mean()
                rmse_values.append(np.sqrt(mse))
        
        metrics = {
            'precision@k': np.mean(precisions) if precisions else 0.0,
            'recall@k': np.mean(recalls) if recalls else 0.0,
            'rmse': np.mean(rmse_values) if rmse_values else 0.0,
            'explained_variance': model.explained_variance_ratio_.sum() if hasattr(model, 'explained_variance_ratio_') else 0.0
        }
        
        print(f"\nModel metrics:")
        print(f"  Precision@{k}: {metrics['precision@k']:.4f}")
        print(f"  Recall@{k}: {metrics['recall@k']:.4f}")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  Explained Variance: {metrics['explained_variance']:.4f}")
        
        return metrics
        
    except FileNotFoundError:
        print(f"Model {model_file} not found. Please train the model first.")
        return {}
    except Exception as e:
        print(f"Error evaluating model: {e}")
        import traceback
        traceback.print_exc()
        return {}

def generate_report():
    """Генерация итогового отчета"""
    print("=" * 50)
    print("FINAL REPORT")
    print("=" * 50)
    
    # Оценка SVD модели
    svd_metrics = evaluate_svd_model()
    if svd_metrics:
        print("\n" + "=" * 50)
        print("SVD MODEL RESULTS")
        print("=" * 50)
        for metric, value in svd_metrics.items():
            print(f"{metric}: {value:.4f}")
    
    # Загрузка статистики EDA
    try:
        eda_stats = pd.read_csv('results/eda_statistics.csv')
        print("\n" + "=" * 50)
        print("DATA STATISTICS")
        print("=" * 50)
        print(eda_stats.to_string(index=False))
    except FileNotFoundError:
        print("\nEDA statistics not found")
    except Exception as e:
        print(f"\nError loading statistics: {e}")
    
    # Сохранение результатов оценки
    if svd_metrics:
        os.makedirs('results', exist_ok=True)
        metrics_df = pd.DataFrame([svd_metrics])
        metrics_df.to_csv('results/svd_evaluation_results.csv', index=False)
        print("\n[OK] Evaluation results saved to results/svd_evaluation_results.csv")

def compare_models():
    """Сравнение всех моделей"""
    print("=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)
    
    # Метрики SVD
    svd_metrics = evaluate_svd_model()
    if svd_metrics:
        print("\nSVD Model (Matrix Factorization):")
        print(f"  Precision@10: {svd_metrics.get('precision@k', 0):.4f}")
        print(f"  Recall@10: {svd_metrics.get('recall@k', 0):.4f}")
        print(f"  RMSE: {svd_metrics.get('rmse', 0):.4f}")
    
    # Метрики LightFM (если есть)
    try:
        lightfm_results = pd.read_csv('results/hyperparameter_tuning_results.csv')
        best_lightfm = lightfm_results.loc[lightfm_results['precision@k'].idxmax()]
        print("\nLightFM (optional model):")
        print(f"  Precision@10: {best_lightfm['precision@k']:.4f}")
        print(f"  Recall@10: {best_lightfm['recall@k']:.4f}")
        print(f"  AUC: {best_lightfm['auc']:.4f}")
    except:
        print("\nLightFM: results not found")
    
    print("\nBaseline models:")
    print("  Average Rating: Coverage metric")
    print("  Similar Users: Collaborative filtering")
    print("  Similar Items: Item-based filtering")

if __name__ == "__main__":
    generate_report()
    compare_models()

