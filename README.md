# Recommendation System Project

A recommendation system based on Amazon Reviews Dataset (Electronics section)

## Project Description

This project implements a complete recommendation system pipeline:
1. Data extraction and cleaning from Amazon Reviews Dataset
2. SQL database creation for data storage
3. Exploratory Data Analysis (EDA)
4. Baseline recommendation models
5. Matrix Factorization model based on SVD (TruncatedSVD)
6. Model quality evaluation

**Optimization for pet project:** The project is optimized for fast processing with limited data volume (2,000,000 records instead of the full 32+ million dataset). This allows testing the entire pipeline quickly on a regular computer.

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

- `src/` - source modules:
  - `data_extraction.py` - data extraction and cleaning from JSON.gz file
  - `database_setup.py` - SQL database creation and data management
  - `eda.py` - data analysis and visualization
  - `baseline_models.py` - baseline recommendation models (average rating, similar users, similar items)
  - `matrix_factorization.py` - matrix factorization model based on SVD/NMF with normalization and improvements
  - `evaluation.py` - model evaluation and report generation
- `scripts/` - utility scripts:
  - `retrain_model.py` - retraining model on new data (if data already in DB)
  - `add_data_and_retrain.py` - full script: extract 2M data + add to DB + retrain
  - `get_recommendations.py` - get recommendations for a specific user
- `main.py` - main file to run the full pipeline
- `streamlit_app.py` - Streamlit web interface
- `requirements.txt` - Python dependencies

## Usage

### Run full pipeline:

```bash
python main.py
```

This will automatically execute all steps:
1. Data extraction and cleaning
2. Database creation
3. EDA analysis
4. Baseline model training
5. Matrix Factorization model training (SVD)
6. Model evaluation
7. Report generation

### Run individual steps:

```bash
# Data extraction
python -m src.data_extraction

# Database creation
python -m src.database_setup

# EDA
python -m src.eda

# Model training
python -m src.matrix_factorization

# Evaluation
python -m src.evaluation
```

### Run Streamlit app:

```bash
streamlit run streamlit_app.py
```

### Get recommendations for a user:

```bash
# List available users
python scripts/get_recommendations.py --list-users

# Get recommendations
python scripts/get_recommendations.py --user-id <USER_ID> --n 10
```

### Add new data and retrain:

```bash
# Add 2M new records and retrain
python scripts/add_data_and_retrain.py

# Retrain on existing data
python scripts/retrain_model.py
```

## Data Requirements

Place `Electronics.json.gz` file in the `data/` folder before running the pipeline.

## Using the Model for Getting Recommendations

### Via script (recommended):

```bash
# Get 10 recommendations for a user
python scripts/get_recommendations.py --user-id A1EXAMPLE --n 10

# List available users
python scripts/get_recommendations.py --list-users

# Get 5 recommendations
python scripts/get_recommendations.py --user-id <USER_ID> --n 5
```

### Via Python code:

```python
from src.matrix_factorization import load_model_with_checkpoints
from scipy.sparse import load_npz
import numpy as np
import pickle
import os

# Load model
model_data = load_model_with_checkpoints('models/svd_model.pkl')
checkpoint_dir = model_data.get('checkpoint_dir', 'checkpoints')

# Load data from checkpoints
user_item_matrix = load_npz(f'{checkpoint_dir}/user_item_matrix.npz')
predictions = np.load(f'{checkpoint_dir}/predictions.npy')

# Load mappings
with open(f'{checkpoint_dir}/user_id_to_idx.pkl', 'rb') as f:
    user_id_to_idx = pickle.load(f)
with open(f'{checkpoint_dir}/item_idx_to_id.pkl', 'rb') as f:
    item_idx_to_id = pickle.load(f)

# Get recommendations for user
user_id = 'A1EXAMPLE'  # User ID
user_idx = user_id_to_idx[user_id]

# User predictions
user_predictions = predictions[user_idx, :]

# Already rated items
user_rated = user_item_matrix[user_idx, :].toarray().flatten()

# Exclude already rated
user_predictions[user_rated > 0] = -1

# Top-10 recommendations
top_indices = np.argsort(user_predictions)[-10:][::-1]
top_scores = user_predictions[top_indices]

# Results
for idx, score in zip(top_indices[top_scores > 0], top_scores[top_scores > 0]):
    item_id = item_idx_to_id[int(idx)]
    print(f"Item {item_id}: predicted rating = {score:.2f}")
```

### Via Streamlit web interface:

```bash
streamlit run streamlit_app.py
```

Then in the interface:
1. Select tab "👤 Recommendations for user"
2. Enter or select `reviewerID`
3. Click "Get recommendations"

## Results

After running the pipeline, the following files will be created:
- `data/electronics_clean.csv` - cleaned data
- `database/recommendation_system.db` - SQLite database
- `results/eda_statistics.csv` - data statistics
- `results/eda_rating_distribution.png` - rating distribution
- `results/eda_top_products.png` - top products
- `results/eda_user_review_distribution.png` - user review distribution
- `results/eda_item_review_distribution.png` - item review distribution
- `results/hyperparameter_tuning_results.csv` - hyperparameter tuning results
- `models/svd_model.pkl` - trained matrix factorization model (SVD)
- `checkpoints/` - checkpoint files for large data structures

## Evaluation Metrics

Models are evaluated using the following metrics:
- **Precision@k** - recommendation precision
- **Recall@k** - recommendation recall
- **RMSE** - Root Mean Squared Error
- **AUC** - Area Under ROC Curve
- **Coverage** - recommendation coverage
- **Explained Variance** - variance explained by the model

## Data Filtering During Retraining

When retraining the model on large datasets (2M+ records), more strict filtering is applied:
- **min_user_interactions=4** (instead of 3) - filters out users with less than 4 reviews
- **min_item_interactions=5** - filters out items with less than 5 reviews

This improves model quality by focusing on users and items with sufficient interaction history.

## Memory Optimization: Checkpoints

For large datasets (2M+ records), the system uses:
- **Sparse matrices** (scipy.sparse.csr_matrix) instead of dense matrices
- **Checkpointing** for large data structures:
  - `user_item_matrix.npz` - user-item interaction matrix
  - `user_factors.npy`, `item_factors.npy` - model factors
  - `predictions.npy` - predicted ratings
  - `user_means.npy` - user mean ratings
  - `user_id_to_idx.pkl`, `item_idx_to_id.pkl` - ID mappings
- **Batch processing** for predictions (default batch_size=10000)
- **float32** data types to reduce memory usage

**Benefits:**
- Memory savings: instead of 11.9 GB, uses ~1-2 GB
- Ability to interrupt and resume training
- Fast model loading from checkpoints

## Technologies

- Python 3.9+
- Pandas, NumPy
- Scikit-learn (TruncatedSVD, NMF)
- SQLite (SQLAlchemy)
- Streamlit
- Matplotlib, Seaborn
- SciPy (sparse matrices)

## Models

- **SVD (TruncatedSVD)**: Main matrix factorization model
  - 150 components
  - 10 iterations
  - Randomized algorithm for efficiency
  - User-centered normalization
  - Rating clipping to [1, 5]
- **NMF (Non-negative Matrix Factorization)**: Alternative model (optional)
  - 100 components
  - 200 iterations
- **Baseline Models**: Simple heuristics for comparison
  - Average Rating
  - Similar Users (collaborative filtering)
  - Similar Items (item-based filtering)

## License

This is a pet project for learning recommendation systems.
