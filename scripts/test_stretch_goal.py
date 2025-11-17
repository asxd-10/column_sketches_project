"""
Test stretch goal: Predicate ordering optimization
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
from pathlib import Path
from src.utils.data_loader import load_processed_column
from src.sketches.multi_column_sketch import MultiColumnSketch, ConjunctiveQuery


def test_ordering_optimization():
    """Compare fixed order vs. optimal order"""
    
    print("STRETCH GOAL: PREDICATE ORDERING OPTIMIZATION")
    
    # Load data
    data = {
        'l_orderkey': load_processed_column('l_orderkey'),
        'l_shipdate': load_processed_column('l_shipdate'),
        'l_discount': load_processed_column('l_discount'),
        'l_quantity': load_processed_column('l_quantity')
    }
    
    num_rows = len(data['l_orderkey'])
    print(f"\nLoaded {num_rows:,} rows")
    
    # Build sketches
    print("\nBuilding sketches...")
    multi_sketch = MultiColumnSketch(data, num_codes=256)
    
    # Test queries with varying selectivity
    test_cases = [
        {
            'name': 'High Variance (90%, 10%, 5%)',
            'query': ConjunctiveQuery([
                ('l_discount', '=', 0.05),      # 9% (most selective)
                ('l_quantity', '<', 30.0),      # 60%
                ('l_orderkey', '<', 5000000)    # 83%
            ])
        },
        {
            'name': 'Medium Variance (50%, 30%, 20%)',
            'query': ConjunctiveQuery([
                ('l_quantity', '<', 25.0),         # ~50%
                ('l_shipdate', '<', 820454400),    # ~33%
                ('l_discount', '<', 0.08)          # ~73%
            ])
        },
        {
            'name': 'Low Variance (All ~50%)',
            'query': ConjunctiveQuery([
                ('l_quantity', '<', 25.0),
                ('l_shipdate', '<', 852076800),
                ('l_discount', '<', 0.05)
            ])
        }
    ]
    
    results = []
    
    for test in test_cases:
        print(f"Test: {test['name']}")
        
        query = test['query']
        
        # Estimate selectivities
        print("\nEstimated selectivities:")
        for pred in query.predicates:
            col = pred[0]
            if pred[1] == '=':
                sel = multi_sketch.estimate_selectivity(col, ('=', pred[2]))
            elif pred[1] == '<':
                sel = multi_sketch.estimate_selectivity(col, ('<', pred[2]))
            elif pred[1] == 'between':
                sel = multi_sketch.estimate_selectivity(col, ('between', pred[2], pred[3]))
            print(f"  {col}: {sel*100:.2f}%")
        
        # Fixed order (as given)
        result_fixed = multi_sketch.query_conjunctive(query)
        
        # Optimal order (sorted by selectivity)
        result_ordered = multi_sketch.query_conjunctive_ordered(query)
        
        # Compare
        improvement = ((result_fixed.total_candidates - result_ordered.total_candidates) / 
                      result_fixed.total_candidates * 100 if result_fixed.total_candidates > 0 else 0)
        
        print(f"\n--- FIXED ORDER ---")
        print(f"  Total candidates evaluated: {result_fixed.total_candidates:,}")
        print(f"  Final candidates: {result_fixed.final_candidates:,}")
        print(f"  Time: {result_fixed.sketch_time_ms:.2f}ms")
        
        print(f"\n--- OPTIMIZED ORDER ---")
        print(f"  Total candidates evaluated: {result_ordered.total_candidates:,}")
        print(f"  Final candidates: {result_ordered.final_candidates:,}")
        print(f"  Time: {result_ordered.sketch_time_ms:.2f}ms")
        
        print(f"\n--- IMPROVEMENT ---")
        print(f"  Candidate reduction: {improvement:.2f}%")
        
        results.append({
            'test_name': test['name'],
            'fixed_candidates': result_fixed.total_candidates,
            'ordered_candidates': result_ordered.total_candidates,
            'improvement_pct': improvement
        })
    
    # Save results
    df = pd.DataFrame(results)
    output_dir = Path('results/benchmarks')
    df.to_csv(output_dir / 'stretch_goal_ordering.csv', index=False)
    
    print("SUMMARY")
    print(df.to_string(index=False))
    print("\nResults saved to: results/benchmarks/stretch_goal_ordering.csv")


if __name__ == "__main__":
    test_ordering_optimization()