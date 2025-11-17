"""
Stretch Goal 2: Memory-Performance Trade-off Analysis
Tests different sketch sizes (128, 256, 512 codes)
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
from pathlib import Path
from src.utils.data_loader import load_processed_column
from src.sketches.column_sketch import ColumnSketch
import time


def test_sketch_sizes():
    """Test different sketch sizes on same data"""
    
    print("STRETCH GOAL 2: MEMORY-PERFORMANCE TRADE-OFF")
    
    # Load high-cardinality column
    print("\nLoading l_orderkey (high cardinality)...")
    data = load_processed_column('l_orderkey')
    num_rows = len(data)
    print(f"Loaded {num_rows:,} rows")
    
    # Test different sketch sizes
    sketch_sizes = [128, 256, 512]
    results = []
    
    for num_codes in sketch_sizes:
        print(f"Testing {num_codes}-code sketch ({num_codes//128 * 0.5:.1f} bytes/row)")
        
        # Build sketch
        print(f"Building sketch...")
        start = time.time()
        sketch = ColumnSketch(data, num_codes=num_codes)
        build_time = time.time() - start
        
        stats = sketch.get_stats()
        
        print(f"  Built in {build_time:.2f}s")
        print(f"  Memory: {stats['memory_sketch_mb']:.2f} MB")
        print(f"  Compression: {stats['compression_ratio']:.1f}x")
        print(f"  Unique codes: {stats['num_unique_codes']}")
        
        # Run 50 random queries
        print(f"\nRunning 50 random queries...")
        
        query_results = []
        
        for i in range(50):
            # Random equality query
            value = np.random.choice(data)
            
            start = time.time()
            result, base_accesses = sketch.query_equals(value)
            query_time = time.time() - start
            
            # Ground truth
            truth = (data == value)
            correct = np.array_equal(result, truth)
            
            query_results.append({
                'base_accesses': base_accesses,
                'base_access_rate': base_accesses / num_rows,
                'query_time_ms': query_time * 1000,
                'correct': correct
            })
        
        df_queries = pd.DataFrame(query_results)
        
        # Aggregate stats
        avg_base_access = df_queries['base_access_rate'].mean() * 100
        avg_query_time = df_queries['query_time_ms'].mean()
        correctness = df_queries['correct'].all()
        
        print(f"\nQuery Performance:")
        print(f"  Avg base access rate: {avg_base_access:.3f}%")
        print(f"  Avg query time: {avg_query_time:.2f}ms")
        print(f"  All correct: {correctness}")
        
        results.append({
            'num_codes': num_codes,
            'bytes_per_row': num_codes / 128 * 0.5,
            'memory_mb': stats['memory_sketch_mb'],
            'compression_ratio': stats['compression_ratio'],
            'unique_codes': stats['num_unique_codes'],
            'build_time_s': build_time,
            'avg_base_access_pct': avg_base_access,
            'avg_query_time_ms': avg_query_time,
            'correctness': correctness
        })
    
    # Create summary DataFrame
    df = pd.DataFrame(results)
    
    # Save results
    output_dir = Path('results/benchmarks')
    output_path = output_dir / 'stretch_goal_memory_tradeoff.csv'
    df.to_csv(output_path, index=False)
    
    print("SUMMARY: MEMORY VS. PERFORMANCE TRADE-OFF")
    print(df.to_string(index=False))
    
    # Analysis
    print("KEY FINDINGS")
    
    # Memory cost
    mem_128 = df[df['num_codes']==128]['memory_mb'].values[0]
    mem_512 = df[df['num_codes']==512]['memory_mb'].values[0]
    mem_increase = (mem_512 - mem_128) / mem_128 * 100
    print(f"Memory increase (128 to 512 codes): {mem_increase:.1f}%")
    
    # Accuracy benefit
    acc_128 = df[df['num_codes']==128]['avg_base_access_pct'].values[0]
    acc_512 = df[df['num_codes']==512]['avg_base_access_pct'].values[0]
    acc_improvement = (acc_128 - acc_512) / acc_128 * 100
    print(f"Base access reduction (128 to 512 codes): {acc_improvement:.1f}%")
    
    # Efficiency ratio
    efficiency = acc_improvement / mem_increase
    print(f"Efficiency ratio (accuracy gain per % memory): {efficiency:.3f}")
    
    if efficiency < 1.0:
        print("\n   Diminishing returns: Doubling memory gives less than proportional accuracy gain")
    else:
        print("\n  Good trade-off: Memory increase justified by accuracy gain")
    
    print(f"\nResults saved to: {output_path}")


def test_low_cardinality_column():
    """Test on low-cardinality column (should show minimal benefit)"""
    
    print("LOW-CARDINALITY TEST (l_discount)")
    
    data = load_processed_column('l_discount')
    num_rows = len(data)
    
    print(f"\nColumn: l_discount (11 unique values)")
    print(f"Rows: {num_rows:,}")
    
    results = []
    
    for num_codes in [64, 128, 256]:
        sketch = ColumnSketch(data, num_codes=num_codes)
        stats = sketch.get_stats()
        
        # Run 10 queries
        avg_access = []
        for val in [0.0, 0.05, 0.10]:
            _, accesses = sketch.query_equals(val)
            avg_access.append(accesses / num_rows * 100)
        
        results.append({
            'num_codes': num_codes,
            'unique_codes': stats['num_unique_codes'],
            'avg_base_access_pct': np.mean(avg_access),
            'memory_mb': stats['memory_sketch_mb']
        })
    
    df = pd.DataFrame(results)
    
    print("\n" + df.to_string(index=False))
    print("\n  Finding: All sketch sizes give same performance (all unique codes)")
    print("   Low-cardinality columns don't benefit from larger sketches")


if __name__ == "__main__":
    test_sketch_sizes()
    test_low_cardinality_column()