"""
Load and parse TPC-H lineitem data into NumPy arrays
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
from datetime import datetime

class LineitemLoader:
    """Load TPC-H lineitem table into memory-efficient NumPy arrays"""
    
    # Column names in order
    COLUMNS = [
        'l_orderkey', 'l_partkey', 'l_suppkey', 'l_linenumber',
        'l_quantity', 'l_extendedprice', 'l_discount', 'l_tax',
        'l_returnflag', 'l_linestatus', 'l_shipdate', 'l_commitdate',
        'l_receiptdate', 'l_shipinstruct', 'l_shipmode', 'l_comment'
    ]
    
    # Data types for Pandas reading
    DTYPES = {
        'l_orderkey': 'int64',
        'l_partkey': 'int64',
        'l_suppkey': 'int64',
        'l_linenumber': 'int32',
        'l_quantity': 'float64',
        'l_extendedprice': 'float64',
        'l_discount': 'float64',
        'l_tax': 'float64',
        'l_returnflag': 'str',
        'l_linestatus': 'str',
        'l_shipinstruct': 'str',
        'l_shipmode': 'str',
        'l_comment': 'str'
    }
    
    def __init__(self, tbl_path: str = 'data/raw/tpch-dbgen/lineitem.tbl'):
        self.tbl_path = Path(tbl_path)
        if not self.tbl_path.exists():
            raise FileNotFoundError(f"TPC-H lineitem.tbl not found at {tbl_path}")
        
        self.data = None
        self.num_rows = None
    
    def load(self, nrows: int = None) -> pd.DataFrame:
        """
        Load lineitem table into Pandas DataFrame.
        
        Args:
            nrows: If specified, load only first N rows (for testing)
        
        Returns:
            DataFrame with all columns
        """
        print(f"Loading lineitem data from {self.tbl_path}...")
        
        # Read pipe-delimited file
        # Note: There's a trailing pipe, so we drop the last empty column
        df = pd.read_csv(
            self.tbl_path,
            sep='|',
            header=None,
            names=self.COLUMNS + ['trailing'],  # Extra column for trailing pipe
            dtype=self.DTYPES,
            parse_dates=['l_shipdate', 'l_commitdate', 'l_receiptdate'],
            nrows=nrows
        )
        
        # Drop trailing empty column
        df = df.drop(columns=['trailing'])
        
        self.data = df
        self.num_rows = len(df)
        
        print(f"✓ Loaded {self.num_rows:,} rows")
        print(f"✓ Memory usage: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
        
        return df
    
    def get_column(self, column_name: str) -> np.ndarray:
        """
        Extract a single column as NumPy array.
        
        Args:
            column_name: Name of column (e.g., 'l_orderkey')
        
        Returns:
            NumPy array of column values
        """
        if self.data is None:
            raise RuntimeError("Must call load() first")
        
        if column_name not in self.data.columns:
            raise ValueError(f"Unknown column: {column_name}")
        
        # Convert dates to Unix timestamps (integers) for sketch compatibility
        if column_name in ['l_shipdate', 'l_commitdate', 'l_receiptdate']:
            return self.data[column_name].astype('int64').values // 10**9  # Convert to seconds
        
        return self.data[column_name].values
    
    def get_columns(self, column_names: List[str]) -> Dict[str, np.ndarray]:
        """Get multiple columns as dictionary of arrays"""
        return {col: self.get_column(col) for col in column_names}
    
    def summary(self):
        """Print summary statistics for key columns"""
        if self.data is None:
            raise RuntimeError("Must call load() first")
        
        print("\n=== LINEITEM SUMMARY ===")
        print(f"Total rows: {self.num_rows:,}\n")
        
        # Columns we care about for sketches
        focus_cols = ['l_orderkey', 'l_shipdate', 'l_discount', 'l_quantity', 'l_linenumber']
        
        for col in focus_cols:
            if col in self.data.columns:
                values = self.data[col]
                print(f"{col}:")
                print(f"  Type: {values.dtype}")
                print(f"  Unique values: {values.nunique():,}")
                
                if values.dtype in ['int32', 'int64', 'float64']:
                    print(f"  Range: {values.min()} to {values.max()}")
                elif values.dtype == 'datetime64[ns]':
                    print(f"  Range: {values.min()} to {values.max()}")
                
                print()


# Quick test function
def test_loader():
    """Test the data loader"""
    loader = LineitemLoader()
    
    # Load first 10K rows for quick test
    df = loader.load(nrows=10000)
    
    print("\n=== SAMPLE DATA ===")
    print(df.head())
    
    print("\n=== COLUMN TYPES ===")
    print(df.dtypes)
    
    # Test extracting specific columns
    orderkey = loader.get_column('l_orderkey')
    discount = loader.get_column('l_discount')
    
    print(f"\n=== EXTRACTED ARRAYS ===")
    print(f"l_orderkey: shape={orderkey.shape}, dtype={orderkey.dtype}")
    print(f"  Sample: {orderkey[:5]}")
    print(f"l_discount: shape={discount.shape}, dtype={discount.dtype}")
    print(f"  Sample: {discount[:5]}")
    
    loader.summary()


def load_processed_column(column_name: str) -> np.ndarray:
    """
    Quick loader for pre-processed .npy files.
    
    Args:
        column_name: e.g., 'l_orderkey'
    
    Returns:
        NumPy array
    """
    path = Path(f'data/processed/{column_name}.npy')
    if not path.exists():
        raise FileNotFoundError(
            f"Processed column not found: {path}\n"
            f"Run 'python scripts/prepare_data.py' first"
        )
    return np.load(path)


if __name__ == "__main__":
    test_loader()