"""
Script for getting recommendations for a user
"""
import sys
import os
import pickle
import numpy as np

# Добавляем корневую директорию в путь для импортов
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.matrix_factorization import load_data_from_db, load_model_with_checkpoints
from scipy.sparse import load_npz

def get_recommendations_for_user(user_id, model_file='models/svd_model.pkl', n_recommendations=10):
    """
    Get recommendations for a specific user
    
    Args:
        user_id: User ID (reviewerID)
        model_file: Path to model file
        n_recommendations: Number of recommendations
    
    Returns:
        List of recommendations in format [(item_id, predicted_rating), ...]
    """
    print("=" * 70)
    print(f"GETTING RECOMMENDATIONS FOR USER: {user_id}")
    print("=" * 70)
    
    # Загружаем модель
    print("\n[1/4] Loading model...")
    try:
        model_data = load_model_with_checkpoints(model_file)
    except FileNotFoundError:
        print(f"ERROR: Model not found: {model_file}")
        print("First train the model: python main.py")
        return None
    
    checkpoint_dir = model_data.get('checkpoint_dir', 'checkpoints')
    
    # Загружаем данные из чекпоинтов
    print("[2/4] Loading data from checkpoints...")
    
    # Загружаем матрицу
    if model_data.get('user_item_matrix') is None:
        if os.path.exists(f'{checkpoint_dir}/user_item_matrix.npz'):
            user_item_matrix = load_npz(f'{checkpoint_dir}/user_item_matrix.npz')
        else:
            print(f"ERROR: Matrix not found in checkpoints!")
            return None
    else:
        user_item_matrix = model_data['user_item_matrix']
    
    # Загружаем предсказания
    if model_data.get('predictions') is None:
        if os.path.exists(f'{checkpoint_dir}/predictions.npy'):
            predictions = np.load(f'{checkpoint_dir}/predictions.npy')
        else:
            print(f"ERROR: Predictions not found in checkpoints!")
            print("Run model training to generate predictions.")
            return None
    else:
        predictions = model_data['predictions']
    
    # Загружаем маппинги
    print("[3/4] Loading index mappings...")
    user_id_to_idx = model_data.get('user_id_to_idx')
    item_idx_to_id = model_data.get('item_idx_to_id')
    
    if user_id_to_idx is None:
        if os.path.exists(f'{checkpoint_dir}/user_id_to_idx.pkl'):
            with open(f'{checkpoint_dir}/user_id_to_idx.pkl', 'rb') as f:
                user_id_to_idx = pickle.load(f)
        else:
            print(f"ERROR: User mapping not found!")
            return None
    
    if item_idx_to_id is None:
        if os.path.exists(f'{checkpoint_dir}/item_idx_to_id.pkl'):
            with open(f'{checkpoint_dir}/item_idx_to_id.pkl', 'rb') as f:
                item_idx_to_id = pickle.load(f)
        else:
            print(f"ERROR: Item mapping not found!")
            return None
    
    # Проверяем, что пользователь существует
    if user_id not in user_id_to_idx:
        print(f"\nERROR: User '{user_id}' not found in model!")
        print(f"Total users in model: {len(user_id_to_idx):,}")
        print("\nExample available users:")
        sample_users = list(user_id_to_idx.keys())[:5]
        for sample_user in sample_users:
            print(f"  - {sample_user}")
        return None
    
    user_idx = user_id_to_idx[user_id]
    
    print(f"[4/4] Getting recommendations...")
    print(f"User index: {user_idx}")
    
    # Получаем предсказания для пользователя
    user_predictions = predictions[user_idx, :]
    
    # Получаем уже оцененные товары
    if hasattr(user_item_matrix, 'nnz'):  # Sparse матрица
        user_rated = user_item_matrix[user_idx, :].toarray().flatten()
    else:
        user_rated = user_item_matrix.iloc[user_idx, :].values if hasattr(user_item_matrix, 'iloc') else user_item_matrix[user_idx, :]
    
    # Исключаем уже оцененные товары
    user_predictions = user_predictions.copy()
    user_predictions[user_rated > 0] = -1
    
    # Получаем топ-N рекомендаций
    top_indices = np.argsort(user_predictions)[-n_recommendations:][::-1]
    top_scores = user_predictions[top_indices]
    
    # Фильтруем положительные предсказания
    positive_mask = top_scores > 0
    
    if positive_mask.sum() == 0:
        print("\nWARNING: Could not find recommendations (all predictions negative or already rated)")
        return []
    
    # Формируем список рекомендаций
    recommendations = []
    for idx, score in zip(top_indices[positive_mask], top_scores[positive_mask]):
        item_id = item_idx_to_id.get(int(idx), f"item_{idx}")
        recommendations.append((item_id, float(score)))
    
    # Выводим результаты
    print(f"\nOK: Found {len(recommendations)} recommendations:\n")
    print(f"{'#':<4} {'Item ID':<20} {'Predicted Rating':<25}")
    print("-" * 50)
    for i, (item_id, score) in enumerate(recommendations, 1):
        print(f"{i:<4} {item_id:<20} {score:<25.2f}")
    
    # Информация о пользователе
    rated_count = (user_rated > 0).sum()
    print(f"\nUser Information:")
    print(f"  - Rated items: {rated_count}")
    print(f"  - Total items in catalog: {len(item_idx_to_id):,}")
    
    return recommendations

def list_sample_users(n=10):
    """Show examples of available users"""
    print("\n" + "=" * 70)
    print("AVAILABLE USERS")
    print("=" * 70)
    
    checkpoint_dir = 'checkpoints'
    if not os.path.exists(f'{checkpoint_dir}/user_id_to_idx.pkl'):
        print("ERROR: Model not found. First train the model.")
        return
    
    with open(f'{checkpoint_dir}/user_id_to_idx.pkl', 'rb') as f:
        user_id_to_idx = pickle.load(f)
    
    print(f"\nTotal users: {len(user_id_to_idx):,}")
    print(f"\nExample users (first {min(n, len(user_id_to_idx))}):\n")
    
    for i, user_id in enumerate(list(user_id_to_idx.keys())[:n], 1):
        print(f"  {i}. {user_id}")
    
    print(f"\nUse any of these IDs to get recommendations.")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Get recommendations for a user')
    parser.add_argument('--user-id', type=str, help='User ID (reviewerID)')
    parser.add_argument('--n', type=int, default=10, help='Number of recommendations (default: 10)')
    parser.add_argument('--list-users', action='store_true', help='Show examples of available users')
    
    args = parser.parse_args()
    
    if args.list_users:
        list_sample_users()
    elif args.user_id:
        recommendations = get_recommendations_for_user(args.user_id, n_recommendations=args.n)
        if recommendations:
            print(f"\nTip: Save results to file:")
            print(f"   python scripts/get_recommendations.py --user-id {args.user_id} --n {args.n} > recommendations_{args.user_id}.txt")
    else:
        print("=" * 70)
        print("RECOMMENDATION SCRIPT USAGE")
        print("=" * 70)
        print("\nUsage examples:")
        print("\n1. Get recommendations for a user:")
        print("   python scripts/get_recommendations.py --user-id <USER_ID> --n 10")
        print("\n2. List available users:")
        print("   python scripts/get_recommendations.py --list-users")
        print("\n3. Get 5 recommendations:")
        print("   python scripts/get_recommendations.py --user-id <USER_ID> --n 5")
        print("\nExample:")
        print("   python scripts/get_recommendations.py --user-id A1EXAMPLE --n 5")

