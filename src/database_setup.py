import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy import Column, String, Float, Integer, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import sqlite3

Base = declarative_base()

def create_database(csv_file, db_name='database/recommendation_system.db'):
    """Создание SQL базы данных из CSV файла"""
    
    # Чтение CSV с отключением предупреждения о смешанных типах
    df = pd.read_csv(csv_file, low_memory=False)
    
    # Преобразование временных меток
    if 'unixReviewTime' in df.columns:
        df['reviewTime'] = pd.to_datetime(df['unixReviewTime'], unit='s', errors='coerce')
    
    # Создание SQLite базы данных
    conn = sqlite3.connect(db_name)
    
    # Создание основных таблиц
    df.to_sql('reviews', conn, if_exists='replace', index=False)
    
    # Создание таблицы пользователей
    if 'reviewerName' in df.columns:
        users = df[['reviewerID', 'reviewerName']].drop_duplicates()
    else:
        users = df[['reviewerID']].drop_duplicates()
        users['reviewerName'] = None
    users.to_sql('users', conn, if_exists='replace', index=False)
    
    # Создание таблицы товаров
    product_cols = ['asin']
    if 'title' in df.columns:
        product_cols.append('title')
    if 'category' in df.columns:
        product_cols.append('category')
    if 'brand' in df.columns:
        product_cols.append('brand')
    if 'description' in df.columns:
        product_cols.append('description')
    
    products = df[product_cols].drop_duplicates(subset=['asin'])
    products.to_sql('products', conn, if_exists='replace', index=False)
    
    # Создание индексов для ускорения запросов
    cursor = conn.cursor()
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_reviews_user ON reviews(reviewerID)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(asin)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_reviews_rating ON reviews(overall)')
    
    conn.commit()
    conn.close()
    
    print(f"База данных {db_name} успешно создана!")
    print(f"Записей в таблице reviews: {len(df)}")
    print(f"Уникальных пользователей: {df['reviewerID'].nunique()}")
    print(f"Уникальных товаров: {df['asin'].nunique()}")

def add_new_data(csv_file, db_name='database/recommendation_system.db'):
    """Добавление новых данных в существующую базу с проверкой дубликатов"""
    df_new = pd.read_csv(csv_file, low_memory=False)
    print(f"Загружено {len(df_new)} записей из {csv_file}")
    
    conn = sqlite3.connect(db_name)
    
    # Проверка на дубликаты отзывов
    try:
        existing_reviews = pd.read_sql_query(
            "SELECT reviewerID, asin, overall FROM reviews", 
            conn
        )
        
        # Удаляем дубликаты по ключевым полям
        key_fields = ['reviewerID', 'asin', 'overall']
        if all(field in df_new.columns for field in key_fields):
            # Создаем ключ для сравнения
            existing_reviews['key'] = (
                existing_reviews['reviewerID'].astype(str) + '_' +
                existing_reviews['asin'].astype(str) + '_' +
                existing_reviews['overall'].astype(str)
            )
            df_new['key'] = (
                df_new['reviewerID'].astype(str) + '_' +
                df_new['asin'].astype(str) + '_' +
                df_new['overall'].astype(str)
            )
            
            # Фильтруем дубликаты
            df_new_unique = df_new[~df_new['key'].isin(existing_reviews['key'])]
            df_new_unique = df_new_unique.drop('key', axis=1)
            
            print(f"После фильтрации дубликатов: {len(df_new_unique)} новых записей")
            
            if len(df_new_unique) == 0:
                print("⚠️ Все записи уже существуют в базе. Нет новых данных для добавления.")
                conn.close()
                return
            
            df_new = df_new_unique
    except Exception as e:
        print(f"⚠️ Не удалось проверить дубликаты: {e}. Добавляем все записи.")
    
    # Добавление новых отзывов
    df_new.to_sql('reviews', conn, if_exists='append', index=False)
    
    # Обновление таблиц пользователей и товаров
    if 'reviewerName' in df_new.columns:
        users_new = df_new[['reviewerID', 'reviewerName']].drop_duplicates()
    else:
        users_new = df_new[['reviewerID']].drop_duplicates()
        users_new['reviewerName'] = None
    
    # Проверка на дубликаты перед добавлением
    existing_users = pd.read_sql_query("SELECT reviewerID FROM users", conn)
    users_new = users_new[~users_new['reviewerID'].isin(existing_users['reviewerID'])]
    if len(users_new) > 0:
        users_new.to_sql('users', conn, if_exists='append', index=False)
    
    product_cols = ['asin']
    if 'title' in df_new.columns:
        product_cols.append('title')
    if 'category' in df_new.columns:
        product_cols.append('category')
    if 'brand' in df_new.columns:
        product_cols.append('brand')
    if 'description' in df_new.columns:
        product_cols.append('description')
    
    products_new = df_new[product_cols].drop_duplicates(subset=['asin'])
    existing_products = pd.read_sql_query("SELECT asin FROM products", conn)
    products_new = products_new[~products_new['asin'].isin(existing_products['asin'])]
    if len(products_new) > 0:
        products_new.to_sql('products', conn, if_exists='append', index=False)
    
    conn.close()
    print(f"Новые данные добавлены в базу {db_name}")

if __name__ == "__main__":
    create_database("data/electronics_clean.csv")

