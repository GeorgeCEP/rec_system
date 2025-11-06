import json
import gzip
import pandas as pd
from collections import Counter

def parse_json_gz(file_path, max_records=2000000):
    """Extract data from gzip JSON file with record limit"""
    data = []
    count = 0
    print(f"Reading data (limit: {max_records:,} records)...")
    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if count >= max_records:
                break
            try:
                data.append(json.loads(line))
                count += 1
                # Print progress every 100k records
                if count % 100000 == 0:
                    print(f"  Read: {count:,} records... ({count/max_records*100:.1f}%)")
            except json.JSONDecodeError:
                continue
    print(f"Total read: {len(data):,} records")
    return data

def clean_data(df):
    """Clean data"""
    print(f"Initial record count: {len(df)}")
    
    # Handle style field (may be dict, which cannot be hashed)
    # Convert dicts to strings for correct processing
    if 'style' in df.columns:
        df['style'] = df['style'].apply(lambda x: str(x) if isinstance(x, dict) else x)
    
    # Remove duplicates by key fields (excluding style and other complex types)
    key_fields = ['reviewerID', 'asin', 'overall']
    df = df.drop_duplicates(subset=key_fields)
    print(f"After removing duplicates: {len(df)}")
    
    # Remove rows with empty values in key fields
    required_fields = ['reviewerID', 'asin', 'overall']
    df = df.dropna(subset=required_fields)
    print(f"After removing empty values: {len(df)}")
    
    # Exclude items with few interactions (<5)
    item_counts = df['asin'].value_counts()
    valid_items = item_counts[item_counts >= 5].index
    df = df[df['asin'].isin(valid_items)]
    print(f"After filtering items (>=5 interactions): {len(df)}")
    
    # Remove users with few interactions (<2) for better quality
    user_counts = df['reviewerID'].value_counts()
    valid_users = user_counts[user_counts >= 2].index
    df = df[df['reviewerID'].isin(valid_users)]
    print(f"After filtering users (>=2 interactions): {len(df)}")
    
    return df

def extract_data(input_file, output_file, max_records=2000000):
    """Main function for data extraction and cleaning
    
    Args:
        input_file: path to input file
        output_file: path to output CSV file
        max_records: maximum number of records to process (default: 2000000)
    """
    print("Extracting data from JSON...")
    data = parse_json_gz(input_file, max_records=max_records)
    print(f"Creating DataFrame from {len(data):,} records...")
    df = pd.DataFrame(data)
    
    print("Cleaning data...")
    df_clean = clean_data(df)
    
    # Save to CSV
    print(f"Saving to {output_file}...")
    df_clean.to_csv(output_file, index=False, encoding='utf-8')
    print(f"Cleaned data saved to {output_file}")
    
    return df_clean

if __name__ == "__main__":
    input_file = "data/Electronics.json.gz"
    output_file = "data/electronics_clean.csv"
    # Increased data volume: 2,000,000 records
    max_records = 2000000
    print(f"Training mode: limit to {max_records:,} records")
    df = extract_data(input_file, output_file, max_records=max_records)
    print(f"\nFinal statistics:")
    print(f"Unique users: {df['reviewerID'].nunique()}")
    print(f"Unique items: {df['asin'].nunique()}")
    print(f"Total interactions: {len(df)}")

