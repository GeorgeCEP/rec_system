import os
import pandas as pd
from src.data_extraction import extract_data
from src.database_setup import create_database, add_new_data
from src.eda import perform_eda
from src.baseline_models import average_rating_model, similar_users_model, similar_items_model, load_data_from_db
from src.matrix_factorization import train_and_save_model
from src.evaluation import generate_report

def main():
    """Main pipeline for recommendation system"""
    
    print("=" * 70)
    print("RECOMMENDATION SYSTEM - FULL PIPELINE")
    print("=" * 70)
    
    # Step 1: Data extraction and cleaning
    # Increased data volume: 2,000,000 records
    MAX_RECORDS = 2000000
    if not os.path.exists("data/electronics_clean.csv"):
        print("\n[Step 1/7] Data extraction and cleaning...")
        print(f"Training mode: limit to {MAX_RECORDS:,} records")
        extract_data("data/Electronics.json.gz", "data/electronics_clean.csv", max_records=MAX_RECORDS)
    else:
        print("\n[Step 1/7] Cleaned data already exists, skipping step 1")
    
    # Step 2: Database creation
    if not os.path.exists("database/recommendation_system.db"):
        print("\n[Step 2/7] Creating database...")
        create_database("data/electronics_clean.csv")
    else:
        print("\n[Step 2/7] Database already exists, skipping step 2")
    
    # Step 3: EDA
    print("\n[Step 3/7] Exploratory Data Analysis...")
    perform_eda()
    
    # Step 4: Baseline models
    print("\n[Step 4/7] Training baseline models...")
    df = load_data_from_db()
    
    print("\n--- Average Rating Model ---")
    avg_ratings = average_rating_model(df)
    
    print("\n--- Similar Users Model ---")
    sample_user = df['reviewerID'].iloc[0]
    similar_users_model(df, sample_user, n_recommendations=5)
    
    print("\n--- Similar Items Model ---")
    sample_item = df['asin'].iloc[0]
    similar_items_model(df, sample_item, n_recommendations=5)
    
    # Step 5: Matrix Factorization Model (SVD)
    print("\n[Step 5/7] Training Matrix Factorization Model (SVD)...")
    print("Using fast SVD-based model instead of LightFM")
    
    try:
        # Improved parameters for large data: more components, more iterations
        model_data, metrics = train_and_save_model(
            n_components=150,  # Increased for better quality on large data
            normalize=True,    # Rating normalization
            use_nmf=False,     # Use SVD (faster), set True for NMF
            max_iter=200,      # For NMF
            min_user_interactions=3,  # Minimum interactions for user
            min_item_interactions=5   # Minimum interactions for item
        )
        print("\nOK: Model successfully trained!")
        print(f"Metrics: {metrics}")
        
        # Verify that model was actually saved
        if os.path.exists('models/svd_model.pkl'):
            print("OK: Model file confirmed: models/svd_model.pkl")
        else:
            print("WARNING: Model was not saved!")
            raise FileNotFoundError("Model was not saved")
            
    except Exception as e:
        print(f"\nERROR: Error training model: {e}")
        import traceback
        traceback.print_exc()
        print("\nTip: Try training the model separately: python -m src.matrix_factorization")
        print("Continuing pipeline execution...")
    
    # Step 6: Final report
    print("\n[Step 6/7] Generating report...")
    generate_report()
    
    # Step 7: Completion
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED!")
    print("=" * 70)
    print("\nCreated files:")
    print("  - data/electronics_clean.csv (cleaned data)")
    print("  - database/recommendation_system.db (SQL database)")
    print("  - results/eda_statistics.csv (EDA statistics)")
    print("  - results/eda_*.png (EDA visualizations)")
    print("  - models/svd_model.pkl (trained matrix factorization model)")
    if os.path.exists('models/lightfm_model.pkl'):
        print("  - models/lightfm_model.pkl (LightFM model, if trained separately)")

if __name__ == "__main__":
    main()

