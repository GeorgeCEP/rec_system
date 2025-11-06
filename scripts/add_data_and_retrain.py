"""
Script for adding 2M new data and retraining the model
"""
import json
import gzip
import pandas as pd
from collections import Counter
import sqlite3
import os
import sys

# Add root directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_extraction import clean_data, parse_json_gz
from src.database_setup import add_new_data
from src.matrix_factorization import retrain_with_new_data

def extract_additional_data(file_path, start_from=2000000, max_records=2000000):
    """
    Extract additional data from JSON.gz file
    
    Args:
        file_path: path to Electronics.json.gz file
        start_from: which record to start from (skip already processed)
        max_records: how many records to extract
    """
    data = []
    count = 0
    skipped = 0
    
    print(f"Extracting data starting from record {start_from:,}...")
    print(f"Will extract up to {max_records:,} new records")
    
    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for line in f:
            # Skip already processed records
            if skipped < start_from:
                skipped += 1
                if skipped % 200000 == 0:
                    print(f"  Skipped: {skipped:,} records... ({skipped/start_from*100:.1f}%)")
                continue
            
            # Read new records
            if count >= max_records:
                break
                
            try:
                data.append(json.loads(line))
                count += 1
                # Print progress every 100k records
                if count % 100000 == 0:
                    print(f"  Read new: {count:,} records... ({count/max_records*100:.1f}%)")
            except json.JSONDecodeError:
                continue
    
    print(f"Total extracted new records: {len(data):,}")
    return data

def check_existing_data(db_name='database/recommendation_system.db'):
    """Check amount of existing data in database"""
    conn = sqlite3.connect(db_name)
    try:
        count = pd.read_sql_query("SELECT COUNT(*) as count FROM reviews", conn)['count'].iloc[0]
        conn.close()
        return count
    except:
        conn.close()
        return 0

def add_and_retrain(input_file='data/Electronics.json.gz', 
                   start_from=2000000, 
                   max_records=2000000,
                   db_name='database/recommendation_system.db',
                   model_file='models/svd_model.pkl',
                   temp_csv='data/new_data_temp.csv'):
    """
    Full process: data extraction, adding to DB and retraining model
    
    Args:
        input_file: path to source JSON.gz file
        start_from: which record to start from (how many already processed)
        max_records: how many new records to extract
        db_name: path to database
        model_file: path to model file
        temp_csv: temporary file for new data
    """
    print("=" * 70)
    print("ADDING NEW DATA AND RETRAINING MODEL")
    print("=" * 70)
    
    # Step 1: Check existing data
    print("\n[Step 1/5] Checking existing data...")
    existing_count = check_existing_data(db_name)
    print(f"Database already has: {existing_count:,} reviews")
    
    # Step 2: Extract new data
    print(f"\n[Step 2/5] Extracting {max_records:,} new records from {input_file}...")
    if not os.path.exists(input_file):
        print(f"ERROR: File {input_file} not found!")
        return False
    
    new_data = extract_additional_data(input_file, start_from=start_from, max_records=max_records)
    
    if len(new_data) == 0:
        print("ERROR: Could not extract new data. Possibly reached end of file.")
        return False
    
    # Step 3: Clean data
    print(f"\n[Step 3/5] Cleaning {len(new_data):,} records...")
    df = pd.DataFrame(new_data)
    df_clean = clean_data(df)
    
    if len(df_clean) == 0:
        print("ERROR: No data left after cleaning!")
        return False
    
    print(f"OK: After cleaning: {len(df_clean):,} records")
    print(f"   Unique users: {df_clean['reviewerID'].nunique():,}")
    print(f"   Unique items: {df_clean['asin'].nunique():,}")
    
    # Step 4: Save to temporary CSV and add to DB
    print(f"\n[Step 4/5] Adding data to database {db_name}...")
    
    # Create data folder if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Save to temporary file
    df_clean.to_csv(temp_csv, index=False, encoding='utf-8')
    print(f"Temporary file saved: {temp_csv}")
    
    # Add to database
    try:
        add_new_data(temp_csv, db_name)
        print(f"OK: Data successfully added to database!")
        
        # Check new count
        new_count = check_existing_data(db_name)
        print(f"Total in database now: {new_count:,} reviews")
        print(f"Added: {new_count - existing_count:,} new reviews")
        
    except Exception as e:
        print(f"ERROR: Error adding to database: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 5: Retrain model
    print(f"\n[Step 5/5] Retraining model on all data...")
    print("This may take some time...")
    print("Applying improved filtering for better model quality")
    
    try:
        # Use stricter filtering for large data
        # This improves model quality by filtering out low-activity users/items
        model_data, metrics = retrain_with_new_data(
            model_file, 
            db_name,
            min_user_interactions=4,  # Stricter filtering for large data
            min_item_interactions=5
        )
        
        print("\n" + "=" * 70)
        print("OK: PROCESS COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"\nNew model metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Remove temporary file
        if os.path.exists(temp_csv):
            os.remove(temp_csv)
            print(f"\nTemporary file {temp_csv} removed")
        
        return True
        
    except Exception as e:
        print(f"\nERROR: Error during model retraining: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Default parameters
    input_file = "data/Electronics.json.gz"
    start_from = 2000000  # Skip first 2M (already processed)
    max_records = 2000000  # Extract 2M new records
    
    print("Settings:")
    print(f"  Input file: {input_file}")
    print(f"  Skip first records: {start_from:,}")
    print(f"  Extract new records: {max_records:,}")
    print(f"  Total will be processed: {start_from + max_records:,} records")
    
    success = add_and_retrain(
        input_file=input_file,
        start_from=start_from,
        max_records=max_records
    )
    
    if success:
        print("\nAll done! Model updated with new data.")
    else:
        print("\nProcess completed with errors.")
        exit(1)
