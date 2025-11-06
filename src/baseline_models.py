import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import sqlite3
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

def load_data_from_db(db_name='database/recommendation_system.db'):
    """Загрузка данных из базы"""
    conn = sqlite3.connect(db_name)
    df = pd.read_sql_query("SELECT * FROM reviews", conn)
    conn.close()
    return df

def average_rating_model(df):
    """Модель на основе среднего рейтинга"""
    print("=" * 50)
    print("МОДЕЛЬ: Рекомендации на основе среднего рейтинга")
    print("=" * 50)
    
    avg_ratings = df.groupby('asin')['overall'].mean().sort_values(ascending=False)
    
    print("\nТоп-10 товаров по среднему рейтингу:")
    for i, (product, rating) in enumerate(avg_ratings.head(10).items(), 1):
        print(f"{i}. Product {product}: {rating:.2f}")
    
    return avg_ratings

def similar_users_model(df, user_id, n_recommendations=10):
    """Поиск похожих пользователей и рекомендации"""
    print("=" * 50)
    print("МОДЕЛЬ: Поиск похожих пользователей")
    print("=" * 50)
    
    # Для больших данных ограничиваем выборку (pivot_table не справляется с очень большими матрицами)
    if len(df) > 100000:
        print(f"Большой объем данных ({len(df):,} записей). Используем выборку для базовой модели...")
        # Берем топ 5000 пользователей по количеству отзывов
        user_counts = df['reviewerID'].value_counts()
        top_users = user_counts.head(5000).index
        df_sample = df[df['reviewerID'].isin(top_users)].copy()
        
        # Берем топ 1000 товаров
        item_counts = df_sample['asin'].value_counts()
        top_items = item_counts.head(1000).index
        df_sample = df_sample[df_sample['asin'].isin(top_items)].copy()
        
        print(f"Используется выборка: {len(df_sample):,} записей, {df_sample['reviewerID'].nunique()} пользователей, {df_sample['asin'].nunique()} товаров")
        df = df_sample
        
        # Проверяем, что пользователь есть в выборке
        if user_id not in df['reviewerID'].values:
            print(f"⚠️ Пользователь {user_id} не найден в выборке. Используем первого пользователя из выборки.")
            user_id = df['reviewerID'].iloc[0]
    
    # Создание user-item матрицы
    user_item_matrix = df.pivot_table(
        index='reviewerID', 
        columns='asin', 
        values='overall', 
        fill_value=0
    )
    
    if user_id not in user_item_matrix.index:
        print(f"Пользователь {user_id} не найден")
        return None
    
    # Вычисление косинусного сходства между пользователями
    print("Вычисление сходства пользователей...")
    user_similarity = cosine_similarity(user_item_matrix)
    user_similarity_df = pd.DataFrame(
        user_similarity, 
        index=user_item_matrix.index, 
        columns=user_item_matrix.index
    )
    
    # Находим похожих пользователей
    similar_users = user_similarity_df[user_id].sort_values(ascending=False).head(11)[1:]
    
    print(f"\nПользователи, похожие на {user_id}:")
    for i, (user, similarity) in enumerate(similar_users.head(5).items(), 1):
        print(f"{i}. User {user}: similarity = {similarity:.4f}")
    
    # Рекомендации на основе похожих пользователей
    user_items = set(user_item_matrix.loc[user_id][user_item_matrix.loc[user_id] > 0].index)
    recommendations = {}
    
    for similar_user in similar_users.head(5).index:
        similar_user_items = set(user_item_matrix.loc[similar_user][user_item_matrix.loc[similar_user] > 0].index)
        new_items = similar_user_items - user_items
        for item in new_items:
            if item not in recommendations:
                recommendations[item] = 0
            recommendations[item] += user_similarity_df.loc[user_id, similar_user]
    
    recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
    
    print(f"\nРекомендации для пользователя {user_id}:")
    for i, (item, score) in enumerate(recommendations, 1):
        print(f"{i}. Product {item}: score = {score:.4f}")
    
    return recommendations

def similar_items_model(df, item_id, n_recommendations=10):
    """Рекомендация похожих товаров"""
    print("=" * 50)
    print("МОДЕЛЬ: Рекомендация похожих товаров")
    print("=" * 50)
    
    # Для больших данных ограничиваем выборку (pivot_table не справляется с очень большими матрицами)
    if len(df) > 100000:
        print(f"Большой объем данных ({len(df):,} записей). Используем выборку для базовой модели...")
        # Берем топ 5000 пользователей по количеству отзывов
        user_counts = df['reviewerID'].value_counts()
        top_users = user_counts.head(5000).index
        df_sample = df[df['reviewerID'].isin(top_users)].copy()
        
        # Берем топ 1000 товаров
        item_counts = df_sample['asin'].value_counts()
        top_items = item_counts.head(1000).index
        df_sample = df_sample[df_sample['asin'].isin(top_items)].copy()
        
        print(f"Используется выборка: {len(df_sample):,} записей, {df_sample['reviewerID'].nunique()} пользователей, {df_sample['asin'].nunique()} товаров")
        df = df_sample
        
        # Проверяем, что товар есть в выборке
        if item_id not in df['asin'].values:
            print(f"⚠️ Товар {item_id} не найден в выборке. Используем первый товар из выборки.")
            item_id = df['asin'].iloc[0]
    
    # Создание item-user матрицы
    item_user_matrix = df.pivot_table(
        index='asin', 
        columns='reviewerID', 
        values='overall', 
        fill_value=0
    )
    
    if item_id not in item_user_matrix.index:
        print(f"Товар {item_id} не найден")
        return None
    
    # Вычисление косинусного сходства между товарами
    print("Вычисление сходства товаров...")
    item_similarity = cosine_similarity(item_user_matrix)
    item_similarity_df = pd.DataFrame(
        item_similarity, 
        index=item_user_matrix.index, 
        columns=item_user_matrix.index
    )
    
    # Находим похожие товары
    similar_items = item_similarity_df[item_id].sort_values(ascending=False).head(n_recommendations + 1)[1:]
    
    print(f"\nТовары, похожие на {item_id}:")
    for i, (item, similarity) in enumerate(similar_items.items(), 1):
        avg_rating = df[df['asin'] == item]['overall'].mean()
        print(f"{i}. Product {item}: similarity = {similarity:.4f}, avg_rating = {avg_rating:.2f}")
    
    return similar_items

if __name__ == "__main__":
    df = load_data_from_db()
    
    # Модель среднего рейтинга
    avg_ratings = average_rating_model(df)
    
    # Модель похожих пользователей
    sample_user = df['reviewerID'].iloc[0]
    similar_users_model(df, sample_user)
    
    # Модель похожих товаров
    sample_item = df['asin'].iloc[0]
    similar_items_model(df, sample_item)

