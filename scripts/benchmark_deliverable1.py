"""
Comprehensive benchmark for Deliverable 1: Single-column baseline.
Generates data for your report.
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
from src.utils.data_loader import load_processed_column
from src.sketches.column_sketch import ColumnSketch
import time
from pathlib import Path


def benchmark_column(column_name: str, num_queries: int = 100) -> pd.DataFrame:
    """
    Run comprehensive benchmark on a column.
    
    Returns DataFrame with results for each query.
    """
    print(f"\n{'='*70}")
    print(f"Benchmarking: {column_name}")
    print('='*70)
    
    # Load data
    data = load_processed_column(column_name)
    print(f"Loaded {len(data):,} rows")
    
    # Build sketch
    print("Building sketch...")
    sketch = ColumnSketch(data, num_codes=256)
    stats = sketch.get_stats()
    
    print(f"Sketch: {stats['num_unique_codes']} unique codes, "
          f"{stats['compression_ratio']:.1f}x compression")
    
    # Generate random queries
    print(f"Running {num_queries} random queries...")
    
    results = []
    
    # Mix of query types
    for i in range(num_queries):
        # Randomly choose query type
        query_type = np.random.choice(['equals', 'less_than', 'between'], p=[0.3, 0.4, 0.3])
        
        if query_type == 'equals':
            # Pick random value from data
            value = np.random.choice(data)
            
            start = time.time()
            result, base_accesses = sketch.query_equals(value)
            sketch_time = time.time() - start
            
            start = time.time()
            truth = (data == value)
            scan_time = time.time() - start
            
        elif query_type == 'less_than':
            # Pick value at random percentile
            percentile = np.random.uniform(10, 90)
            value = np.percentile(data, percentile)
            
            start = time.time()
            result, base_accesses = sketch.query_less_than(value)
            sketch_time = time.time() - start
            
            start = time.time()
            truth = (data < value)
            scan_time = time.time() - start
            
        else:  # between
            p1, p2 = sorted(np.random.uniform(10, 90, size=2))
            low = np.percentile(data, p1)
            high = np.percentile(data, p2)
            
            start = time.time()
            result, base_accesses = sketch.query_between(low, high)
            sketch_time = time.time() - start
            
            start = time.time()
            truth = (data >= low) & (data <= high)
            scan_time = time.time() - start
        
        # Record results
        selectivity = np.sum(truth) / len(data)
        base_access_rate = base_accesses / len(data)
        speedup = scan_time / sketch_time if sketch_time > 0 else 0
        correct = np.array_equal(result, truth)
        
        results.append({
            'column': column_name,
            'query_id': i,
            'query_type': query_type,
            'selectivity': selectivity,
            'base_accesses': base_accesses,
            'base_access_rate': base_access_rate,
            'sketch_time_ms': sketch_time * 1000,
            'scan_time_ms': scan_time * 1000,
            'speedup': speedup,
            'correct': correct
        })
    
    df = pd.DataFrame(results)
    
    # Print summary
    print(f"\nResults summary:")
    print(f"  Queries run: {len(df)}")
    print(f"  All correct: {df['correct'].all()}")
    print(f"  Avg base access rate: {df['base_access_rate'].mean()*100:.3f}%")
    print(f"  Avg speedup: {df['speedup'].mean():.2f}x")
    print(f"  Speedup by query type:")
    for qtype in ['equals', 'less_than', 'between']:
        subset = df[df['query_type'] == qtype]
        if len(subset) > 0:
            print(f"    {qtype}: {subset['speedup'].mean():.2f}x")
    
    return df


def main():
    """Run full Deliverable 1 benchmark"""
    print("="*70)
    print("DELIVERABLE 1: SINGLE-COLUMN BASELINE BENCHMARK")
    print("="*70)
    
    # Benchmark multiple columns
    columns = ['l_orderkey', 'l_discount', 'l_quantity']
    
    all_results = []
    for col in columns:
        df = benchmark_column(col, num_queries=100)
        all_results.append(df)
    
    # Combine results
    combined = pd.concat(all_results, ignore_index=True)
    
    # Save to CSV
    output_dir = Path('results/benchmarks')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / 'deliverable1_baseline.csv'
    combined.to_csv(output_path, index=False)
    
    print(f"\n{'='*70}")
    print(f"Benchmark complete!")
    print(f"Results saved to: {output_path}")
    print(f"Total queries: {len(combined)}")
    print(f"All correct: {combined['correct'].all()}")
    print(f"\nOverall statistics:")
    print(f"  Avg base access rate: {combined['base_access_rate'].mean()*100:.3f}%")
    print(f"  Avg speedup: {combined['speedup'].mean():.2f}x")
    print(f"  Min speedup: {combined['speedup'].min():.2f}x")
    print(f"  Min speedup: {combined['speedup'].min():.2f}x")
    print(f"  Max speedup: {combined['speedup'].max():.2f}x")
    print('='*70)


if __name__ == "__main__":
    main()