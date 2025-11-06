import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
import sqlite3

def load_data_from_db(db_name='database/recommendation_system.db'):
    """Загрузка данных из базы"""
    conn = sqlite3.connect(db_name)
    df = pd.read_sql_query("SELECT * FROM reviews", conn)
    try:
        products = pd.read_sql_query("SELECT * FROM products", conn)
    except:
        products = pd.DataFrame()
    conn.close()
    return df, products

def perform_eda():
    """Выполнение EDA"""
    df, products = load_data_from_db()
    
    # Настройка стиля
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)
    
    # 1. Распределение рейтингов
    plt.figure(figsize=(10, 6))
    rating_dist = df['overall'].value_counts().sort_index()
    plt.bar(rating_dist.index, rating_dist.values, color='skyblue')
    plt.xlabel('Рейтинг')
    plt.ylabel('Количество отзывов')
    plt.title('Распределение рейтингов')
    plt.xticks(range(1, 6))
    plt.tight_layout()
    plt.savefig('results/eda_rating_distribution.png', dpi=150)
    plt.close()
    
    # 2. Топ товаров по количеству отзывов
    plt.figure(figsize=(12, 6))
    top_products = df['asin'].value_counts().head(20)
    plt.barh(range(len(top_products)), top_products.values, color='coral')
    plt.yticks(range(len(top_products)), [f"Product {pid[:8]}..." for pid in top_products.index])
    plt.xlabel('Количество отзывов')
    plt.title('Топ-20 товаров по количеству отзывов')
    plt.tight_layout()
    plt.savefig('results/eda_top_products.png', dpi=150)
    plt.close()
    
    # 3. Распределение количества отзывов на пользователя
    plt.figure(figsize=(10, 6))
    user_review_counts = df['reviewerID'].value_counts()
    plt.hist(user_review_counts.values, bins=50, color='lightgreen', edgecolor='black')
    plt.xlabel('Количество отзывов')
    plt.ylabel('Количество пользователей')
    plt.title('Распределение количества отзывов на пользователя')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('results/eda_user_review_distribution.png', dpi=150)
    plt.close()
    
    # 4. Распределение количества отзывов на товар
    plt.figure(figsize=(10, 6))
    item_review_counts = df['asin'].value_counts()
    plt.hist(item_review_counts.values, bins=50, color='lightcoral', edgecolor='black')
    plt.xlabel('Количество отзывов')
    plt.ylabel('Количество товаров')
    plt.title('Распределение количества отзывов на товар')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('results/eda_item_review_distribution.png', dpi=150)
    plt.close()
    
    # 5. Статистика
    print("=" * 50)
    print("ОСНОВНАЯ СТАТИСТИКА")
    print("=" * 50)
    print(f"Всего отзывов: {len(df):,}")
    print(f"Уникальных пользователей: {df['reviewerID'].nunique():,}")
    print(f"Уникальных товаров: {df['asin'].nunique():,}")
    print(f"\nСредний рейтинг: {df['overall'].mean():.2f}")
    print(f"Медианный рейтинг: {df['overall'].median():.2f}")
    print(f"\nСреднее количество отзывов на пользователя: {user_review_counts.mean():.2f}")
    print(f"Медианное количество отзывов на пользователя: {user_review_counts.median():.2f}")
    print(f"\nСреднее количество отзывов на товар: {item_review_counts.mean():.2f}")
    print(f"Медианное количество отзывов на товар: {item_review_counts.median():.2f}")
    
    # 6. Матрица разреженности
    sparsity = 1 - len(df) / (df['reviewerID'].nunique() * df['asin'].nunique())
    print(f"\nРазреженность матрицы взаимодействий: {sparsity:.4f} ({sparsity*100:.2f}%)")
    
    # Сохранение статистики
    stats = {
        'total_reviews': len(df),
        'unique_users': df['reviewerID'].nunique(),
        'unique_products': df['asin'].nunique(),
        'avg_rating': df['overall'].mean(),
        'median_rating': df['overall'].median(),
        'sparsity': sparsity
    }
    
    stats_df = pd.DataFrame([stats])
    stats_df.to_csv('results/eda_statistics.csv', index=False)
    print("\nСтатистика сохранена в results/eda_statistics.csv")
    print("Визуализации сохранены в PNG файлы")

if __name__ == "__main__":
    perform_eda()

