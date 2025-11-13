"""
Test column sketch on TPC-H lineitem data.
"""

import sys
sys.path.append('.')

import numpy as np
from src.utils.data_loader import load_processed_column
from src.sketches.column_sketch import ColumnSketch
import time


def test_column(column_name: str, test_queries: list):
    """Test sketch on a specific TPC-H column"""
    print(f"\n{'='*60}")
    print(f"Testing: {column_name}")
    print('='*60)
    
    # Load data
    print("\nLoading data...")
    data = load_processed_column(column_name)
    print(f"✓ Loaded {len(data):,} rows")
    print(f"  Range: [{data.min()}, {data.max()}]")
    print(f"  Unique values: {len(np.unique(data)):,}")
    
    # Build sketch
    print("\nBuilding sketch...")
    start = time.time()
    sketch = ColumnSketch(data, num_codes=256)
    build_time = time.time() - start
    
    print(f"✓ Sketch built in {build_time:.2f}s")
    
    # Show stats
    stats = sketch.get_stats()
    print(f"\nSketch statistics:")
    print(f"  Unique codes: {stats['num_unique_codes']}")
    print(f"  Non-unique codes: {stats['num_nonunique_codes']}")
    print(f"  Memory (base): {stats['memory_base_mb']:.1f} MB")
    print(f"  Memory (sketch): {stats['memory_sketch_mb']:.1f} MB")
    print(f"  Compression: {stats['compression_ratio']:.1f}x")
    
    # Run test queries
    print(f"\n--- Running {len(test_queries)} Test Queries ---")
    
    total_base_accesses = 0
    all_correct = True
    
    for i, (query_type, *params) in enumerate(test_queries, 1):
        if query_type == 'equals':
            value = params[0]
            
            # Sketch query
            start = time.time()
            result, base_accesses = sketch.query_equals(value)
            sketch_time = time.time() - start
            
            # Ground truth (full scan)
            start = time.time()
            truth = (data == value)
            scan_time = time.time() - start
            
            query_str = f"col = {value}"
            
        elif query_type == 'less_than':
            value = params[0]
            
            start = time.time()
            result, base_accesses = sketch.query_less_than(value)
            sketch_time = time.time() - start
            
            start = time.time()
            truth = (data < value)
            scan_time = time.time() - start
            
            query_str = f"col < {value}"
            
        elif query_type == 'between':
            low, high = params
            
            start = time.time()
            result, base_accesses = sketch.query_between(low, high)
            sketch_time = time.time() - start
            
            start = time.time()
            truth = (data >= low) & (data <= high)
            scan_time = time.time() - start
            
            query_str = f"{low} <= col <= {high}"
        
        # Verify correctness
        correct = np.array_equal(result, truth)
        all_correct = all_correct and correct
        
        selectivity = np.sum(truth) / len(data) * 100
        base_access_pct = base_accesses / len(data) * 100
        speedup = scan_time / sketch_time if sketch_time > 0 else 0
        
        print(f"\nQuery {i}: {query_str}")
        print(f"  Selectivity: {selectivity:.2f}%")
        print(f"  Base accesses: {base_accesses:,} ({base_access_pct:.3f}%)")
        print(f"  Sketch time: {sketch_time*1000:.2f}ms")
        print(f"  Scan time: {scan_time*1000:.2f}ms")
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Correct: {correct}")
        
        total_base_accesses += base_accesses
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  All queries correct: {all_correct}")
    print(f"  Avg base accesses per query: {total_base_accesses/len(test_queries):,.0f}")
    print(f"  Avg base access rate: {total_base_accesses/len(test_queries)/len(data)*100:.3f}%")
    print('='*60)


def main():
    """Run tests on multiple columns"""
    
    # Test l_orderkey (high cardinality)
    test_column('l_orderkey', [
        ('equals', 1000000),
        ('equals', 3000000),
        ('less_than', 2000000),
        ('between', 1000000, 3000000),
    ])
    
    # Test l_discount (low cardinality)
    test_column('l_discount', [
        ('equals', 0.05),
        ('less_than', 0.05),
        ('between', 0.02, 0.07),
    ])
    
    # Test l_quantity (medium cardinality)
    test_column('l_quantity', [
        ('equals', 25.0),
        ('less_than', 30.0),
        ('between', 20.0, 40.0),
    ])


if __name__ == "__main__":
    main()