"""
Load full lineitem table and save processed version for faster loading.
Run once to prepare data.
"""

import sys
sys.path.append('.')

from src.utils.data_loader import LineitemLoader
import numpy as np
from pathlib import Path

def prepare_data():
    """Load full dataset and save key columns as NumPy arrays"""
    
    print("=== PREPARING FULL LINEITEM DATASET ===\n")
    
    # Load full table
    loader = LineitemLoader()
    df = loader.load()  # No nrows limit = full dataset
    
    # Show summary
    loader.summary()
    
    # Save columns we'll use for sketches as .npy files (faster loading)
    output_dir = Path('data/processed')
    output_dir.mkdir(exist_ok=True)
    
    columns_to_save = ['l_orderkey', 'l_shipdate', 'l_discount', 'l_quantity', 'l_linenumber']
    
    for col in columns_to_save:
        arr = loader.get_column(col)
        output_path = output_dir / f'{col}.npy'
        np.save(output_path, arr)
        print(f"Saved {col}: {arr.shape} {arr.dtype} to {output_path}")
    
    # Save full DataFrame as well for reference
    csv_path = output_dir / 'lineitem_full.csv'
    print(f"\nSaving full table to {csv_path} (this may take a minute)...")
    df.to_csv(csv_path, index=False)
    
    print("\n=== PREPARATION COMPLETE ===")
    print("You can now load data quickly using:")
    print("  arr = np.load('data/processed/l_orderkey.npy')")

if __name__ == "__main__":
    prepare_data()