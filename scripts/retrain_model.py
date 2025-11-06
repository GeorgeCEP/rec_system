"""
Script for retraining the model on new data
"""
import sys
import os

# Add root directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.matrix_factorization import retrain_with_new_data

if __name__ == "__main__":
    print("=" * 70)
    print("RETRAINING MODEL ON NEW DATA")
    print("=" * 70)
    print("\nMake sure new data is added to the database!")
    print("To add data use: src.database_setup.add_new_data()")
    print("\nStarting model retraining...")
    
    try:
        # Use improved filtering for large data
        model_data, metrics = retrain_with_new_data(
            min_user_interactions=4,  # Stricter filtering
            min_item_interactions=5
        )
        print("\n" + "=" * 70)
        print("OK: RETRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"\nNew metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    except Exception as e:
        print(f"\nERROR: Error during retraining: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

