"""
Comprehensive benchmark for Deliverable 2.
Generates data for report tables and plots.
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
from pathlib import Path
from src.utils.data_loader import load_processed_column
from src.sketches.multi_column_sketch import MultiColumnSketch, ConjunctiveQuery


def benchmark_predicate_count():
    """Vary number of predicates, measure improvement"""
    
    print("="*70)
    print("BENCHMARK: Predicate Count Scaling")
    print("="*70)
    
    # Load 4 columns
    data = {
        'l_orderkey': load_processed_column('l_orderkey'),
        'l_shipdate': load_processed_column('l_shipdate'),
        'l_discount': load_processed_column('l_discount'),
        'l_quantity': load_processed_column('l_quantity')
    }
    
    num_rows = len(data['l_orderkey'])
    print(f"Loaded {num_rows:,} rows\n")
    
    # Build sketches
    print("Building sketches...")
    multi_sketch = MultiColumnSketch(data, num_codes=256)
    
    results = []
    
    # Generate queries with 1-4 predicates
    queries = [
        # 1 predicate
        ConjunctiveQuery([
            ('l_discount', '=', 0.05)
        ]),
        # 2 predicates
        ConjunctiveQuery([
            ('l_discount', '=', 0.05),
            ('l_quantity', '<', 30.0)
        ]),
        # 3 predicates
        ConjunctiveQuery([
            ('l_discount', '=', 0.05),
            ('l_quantity', '<', 30.0),
            ('l_shipdate', '<', 820454400)
        ]),
        # 4 predicates
        ConjunctiveQuery([
            ('l_discount', '=', 0.05),
            ('l_quantity', '<', 30.0),
            ('l_shipdate', '<', 820454400),
            ('l_orderkey', '<', 3000000)
        ])
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\nQuery with {i} predicate(s)...")
        
        result_coord = multi_sketch.query_conjunctive(query)
        result_naive = multi_sketch.query_naive(query)
        
        reduction_pct = ((result_naive.base_accesses - result_coord.base_accesses) / 
                        result_naive.base_accesses * 100 if result_naive.base_accesses > 0 else 0)
        
        results.append({
            'num_predicates': i,
            'naive_accesses': result_naive.base_accesses,
            'naive_pct': result_naive.base_accesses / num_rows * 100,
            'coord_accesses': result_coord.base_accesses,
            'coord_pct': result_coord.base_accesses / num_rows * 100,
            'reduction_pct': reduction_pct,
            'reduction_factor': result_naive.base_accesses / max(result_coord.base_accesses, 1)
        })
    
    df = pd.DataFrame(results)
    
    # Save
    output_dir = Path('results/benchmarks')
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'deliverable2_predicate_scaling.csv', index=False)
    
    print("\n" + "="*70)
    print("Results saved to: results/benchmarks/deliverable2_predicate_scaling.csv")
    print("="*70)
    
    return df


def benchmark_selectivity():
    """Vary selectivity, measure improvement"""
    
    print("\n" + "="*70)
    print("BENCHMARK: Selectivity Impact")
    print("="*70)
    
    data = {
        'l_shipdate': load_processed_column('l_shipdate'),
        'l_discount': load_processed_column('l_discount'),
        'l_quantity': load_processed_column('l_quantity')
    }
    
    num_rows = len(data['l_shipdate'])
    print(f"Loaded {num_rows:,} rows\n")
    
    print("Building sketches...")
    multi_sketch = MultiColumnSketch(data, num_codes=256)
    
    # Generate queries with varying selectivity
    test_queries = [
        {
            'name': 'Low Selectivity (25%)',
            'query': ConjunctiveQuery([
                ('l_shipdate', '<', 852076800),  # Before 1997
                ('l_quantity', '<', 40.0)
            ])
        },
        {
            'name': 'Medium Selectivity (5%)',
            'query': ConjunctiveQuery([
                ('l_shipdate', 'between', 757382400, 788918400),  # 1994
                ('l_discount', 'between', 0.05, 0.07)
            ])
        },
        {
            'name': 'High Selectivity (0.001%)',
            'query': ConjunctiveQuery([
                ('l_shipdate', '=', 757382400),
                ('l_discount', '=', 0.05),
                ('l_quantity', '=', 25.0)
            ])
        }
    ]
    
    results = []
    
    for test in test_queries:
        print(f"\n{test['name']}...")
        query = test['query']
        
        result_coord = multi_sketch.query_conjunctive(query)
        result_naive = multi_sketch.query_naive(query)
        
        reduction_factor = result_naive.base_accesses / max(result_coord.base_accesses, 1)
        
        results.append({
            'selectivity_name': test['name'],
            'final_selectivity_pct': result_coord.num_matches / num_rows * 100,
            'naive_accesses': result_naive.base_accesses,
            'coord_accesses': result_coord.base_accesses,
            'reduction_factor': reduction_factor
        })
    
    df = pd.DataFrame(results)
    df.to_csv('results/benchmarks/deliverable2_selectivity.csv', index=False)
    
    print("\n" + "="*70)
    print("Results saved to: results/benchmarks/deliverable2_selectivity.csv")
    print("="*70)
    
    return df


def main():
    print("="*70)
    print("DELIVERABLE 2: COMPREHENSIVE BENCHMARK")
    print("="*70)
    
    df_scaling = benchmark_predicate_count()
    df_selectivity = benchmark_selectivity()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print("\nPredicate Count Scaling:")
    print(df_scaling.to_string(index=False))
    
    print("\n\nSelectivity Impact:")
    print(df_selectivity.to_string(index=False))
    
    print("\n" + "="*70)
    print("DELIVERABLE 2 BENCHMARK COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()