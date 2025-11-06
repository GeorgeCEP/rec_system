"""
Streamlit web interface for recommendation system
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sqlite3
import os
from src.matrix_factorization import load_data_from_db, prepare_user_item_matrix, get_recommendations
from src.baseline_models import average_rating_model, similar_users_model, similar_items_model, load_data_from_db as load_baseline_data

# Page configuration
st.set_page_config(
    page_title="Recommendation System",
    page_icon="🎯",
    layout="wide"
)

# Header
st.title("🎯 Amazon Electronics Recommendation System")
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Settings")
db_name = st.sidebar.selectbox(
    "Database",
    ["database/recommendation_system.db"],
    index=0
)

# Data loading cache
@st.cache_data
def load_model():
    """Load trained model"""
    try:
        with open('models/svd_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        return None

@st.cache_data
def load_reviews_data():
    """Load review data"""
    reviews, products = load_data_from_db(db_name)
    return reviews, products

# Load data
model_data = load_model()
if model_data is None:
    st.error("ERROR: Model not found! Please train the model first by running: `python main.py`")
    st.stop()

reviews, products = load_reviews_data()

# Load data from checkpoints if needed
checkpoint_dir = model_data.get('checkpoint_dir', 'checkpoints')
if model_data.get('user_item_matrix') is None:
    if os.path.exists(f'{checkpoint_dir}/user_item_matrix.npz'):
        from scipy.sparse import load_npz
        user_item_matrix = load_npz(f'{checkpoint_dir}/user_item_matrix.npz')
        st.info("WARNING: Using sparse matrix from checkpoint. Some features may be limited.")
    else:
        st.error("ERROR: Matrix not found in model or checkpoints!")
        st.stop()
else:
    user_item_matrix = model_data['user_item_matrix']

if model_data.get('predictions') is None:
    if os.path.exists(f'{checkpoint_dir}/predictions.npy'):
        import numpy as np
        predictions_df = np.load(f'{checkpoint_dir}/predictions.npy')
        st.info("WARNING: Predictions loaded from checkpoint (numpy array).")
    else:
        st.error("ERROR: Predictions not found!")
        st.stop()
else:
    predictions_df = model_data['predictions']

model = model_data.get('model') or model_data.get('svd')
model_type = model_data.get('model_type', 'svd')
n_components = model_data.get('n_components', 'unknown')
is_normalized = model_data.get('normalize', False)

# Main content
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Home",
    "👤 User Recommendations",
    "📊 Statistics",
    "📈 Model Comparison",
    "ℹ️ About"
])

with tab1:
    st.header("Добро пожаловать!")
    st.markdown("""
    ### Это веб-интерфейс рекомендательной системы на основе Amazon Reviews Dataset
    
    **Доступные функции:**
    - ✅ Рекомендации для пользователей на основе SVD модели
    - ✅ Базовые модели (средний рейтинг, похожие пользователи, похожие товары)
    - ✅ Статистика и метрики моделей
    - ✅ Сравнение различных подходов
    
    **Используемые модели:**
    - 🎯 SVD (TruncatedSVD) - основная модель матричной факторизации
    - 📊 NMF (опционально) - итеративная модель с эпохами
    - 📊 Базовые модели - простые эвристики для сравнения
    
    **Улучшения модели:**
    - ✅ Нормализация рейтингов (user-centered)
    - ✅ Ограничение предсказаний диапазоном [1, 5]
    - ✅ Увеличенное количество компонентов
    - ✅ Поддержка дообучения на новых данных
    """)
    
    # Быстрая статистика
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Всего пользователей", f"{user_item_matrix.shape[0]:,}")
    with col2:
        st.metric("Всего товаров", f"{user_item_matrix.shape[1]:,}")
    with col3:
        st.metric("Всего отзывов", f"{len(reviews):,}")
    with col4:
        if hasattr(model, 'explained_variance_ratio_'):
            explained_var = model.explained_variance_ratio_.sum()
        else:
            explained_var = 0.0
        st.metric("Объясненная дисперсия", f"{explained_var:.3f}")
    
    # Информация о модели
    st.info(f"""
    **Информация о модели:**
    - Тип: {model_type.upper()}
    - Компоненты: {n_components}
    - Нормализация: {'Да' if is_normalized else 'Нет'}
    """)

with tab2:
    st.header("👤 Рекомендации для пользователя")
    
    # Выбор пользователя
    user_ids = list(user_item_matrix.index)
    selected_user = st.selectbox(
        "Выберите пользователя",
        user_ids[:1000],  # Ограничиваем для производительности
        index=0
    )
    
    if selected_user:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📝 История пользователя")
            user_reviews = reviews[reviews['reviewerID'] == selected_user]
            if len(user_reviews) > 0:
                st.write(f"**Пользователь оценил {len(user_reviews)} товаров:**")
                display_reviews = user_reviews[['asin', 'overall', 'reviewTime']].head(10)
                st.dataframe(display_reviews, use_container_width=True)
            else:
                st.info("У пользователя нет отзывов")
        
        with col2:
            st.subheader("🎯 Рекомендации")
            n_recommendations = st.slider("Количество рекомендаций", 5, 20, 10)
            
            if st.button("Получить рекомендации", type="primary"):
                recommendations = get_recommendations(
                    selected_user,
                    predictions_df,
                    user_item_matrix,
                    n_recommendations=n_recommendations
                )
                
                if recommendations is not None and len(recommendations) > 0:
                    st.success(f"✅ Найдено {len(recommendations)} рекомендаций")
                    
                    rec_df = pd.DataFrame({
                        'Товар (ASIN)': recommendations.index,
                        'Предсказанный рейтинг': recommendations.values
                    })
                    st.dataframe(rec_df, use_container_width=True)
                    
                    # Визуализация
                    st.bar_chart(recommendations)
                else:
                    st.warning("⚠️ Не удалось найти рекомендации для этого пользователя")

with tab3:
    st.header("📊 Статистика и метрики")
    
    # Статистика данных
    st.subheader("Статистика данных")
    try:
        eda_stats = pd.read_csv('results/eda_statistics.csv')
        st.dataframe(eda_stats, use_container_width=True)
    except:
        st.info("Статистика EDA не найдена")
    
    # Метрики модели
    st.subheader("Метрики SVD модели")
    try:
        eval_results = pd.read_csv('results/svd_evaluation_results.csv')
        st.dataframe(eval_results, use_container_width=True)
        
        # Визуализация метрик
        if len(eval_results) > 0:
            metrics_to_show = ['precision@k', 'recall@k', 'rmse']
            available_metrics = [m for m in metrics_to_show if m in eval_results.columns]
            if available_metrics:
                st.bar_chart(eval_results[available_metrics])
    except:
        st.info("Результаты оценки не найдены. Запустите: `python evaluation.py`")
    
    # Распределение рейтингов
    st.subheader("Распределение рейтингов")
    rating_dist = reviews['overall'].value_counts().sort_index()
    st.bar_chart(rating_dist)

with tab4:
    st.header("📈 Сравнение моделей")
    
    # Базовые модели
    st.subheader("Базовые модели")
    df = load_baseline_data()
    
    with st.expander("Модель среднего рейтинга"):
        avg_ratings = average_rating_model(df)
        top_10 = avg_ratings.head(10)
        st.dataframe(top_10.reset_index(), use_container_width=True)
    
    with st.expander("Модель похожих пользователей"):
        sample_user = st.selectbox("Выберите пользователя для теста", df['reviewerID'].unique()[:100], key="user_sim")
        if sample_user:
            recommendations = similar_users_model(df, sample_user, n_recommendations=5)
            if recommendations:
                rec_df = pd.DataFrame(recommendations, columns=['Товар', 'Score'])
                st.dataframe(rec_df, use_container_width=True)
    
    with st.expander("Модель похожих товаров"):
        sample_item = st.selectbox("Выберите товар для теста", df['asin'].unique()[:100], key="item_sim")
        if sample_item:
            similar_items = similar_items_model(df, sample_item, n_recommendations=5)
            if similar_items is not None:
                items_df = pd.DataFrame({
                    'Товар': similar_items.index,
                    'Similarity': similar_items.values
                })
                st.dataframe(items_df, use_container_width=True)

with tab5:
    st.header("ℹ️ О проекте")
    st.markdown("""
    ### Рекомендательная система на базе Amazon Reviews Dataset
    
    **Описание:**
    Этот проект реализует полный pipeline рекомендательной системы:
    1. Извлечение и очистка данных из Amazon Reviews Dataset (Electronics)
    2. Создание SQL базы данных для хранения данных
    3. Exploratory Data Analysis (EDA)
    4. Базовые модели рекомендаций
    5. Модель матричной факторизации на основе SVD
    6. Оценка качества моделей
    
    **Технологии:**
    - Python
    - Pandas, NumPy
    - Scikit-learn (TruncatedSVD)
    - SQLite
    - Streamlit
    
    **Модели:**
    - **SVD (TruncatedSVD)**: Основная модель матричной факторизации
    - **Average Rating**: Рекомендации на основе среднего рейтинга
    - **Similar Users**: Collaborative filtering на основе похожих пользователей
    - **Similar Items**: Item-based filtering
    
    **Метрики:**
    - Precision@k
    - Recall@k
    - RMSE
    - Explained Variance
    
    **Автор:** Pet Project для изучения рекомендательных систем
    """)

# Футер
st.markdown("---")
st.markdown("📝 **Рекомендательная система** | Pet Project")

