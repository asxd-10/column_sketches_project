"""
Test multi-column sketch on TPC-H lineitem data.
This demonstrates Deliverable 2's key contribution.
"""

import sys
sys.path.append('.')

import numpy as np
from src.utils.data_loader import load_processed_column
from src.sketches.multi_column_sketch import MultiColumnSketch, ConjunctiveQuery
import time


def test_tpch_q6_pattern():
    """
    Test on TPC-H Query 6 pattern:
    WHERE l_shipdate BETWEEN date1 AND date2
      AND l_discount BETWEEN X AND Y
      AND l_quantity < Z
    """
    print("="*70)
    print("DELIVERABLE 2: MULTI-COLUMN COORDINATION ON TPC-H")
    print("="*70)
    
    # Load columns
    print("\nLoading TPC-H lineitem columns...")
    data = {
        'l_shipdate': load_processed_column('l_shipdate'),
        'l_discount': load_processed_column('l_discount'),
        'l_quantity': load_processed_column('l_quantity')
    }
    
    num_rows = len(data['l_shipdate'])
    print(f"✓ Loaded {num_rows:,} rows")
    
    # Build multi-column sketch
    print("\nBuilding multi-column sketch...")
    start = time.time()
    multi_sketch = MultiColumnSketch(data, num_codes=256)
    build_time = time.time() - start
    print(f"✓ Built in {build_time:.2f}s")
    
    # Show stats
    stats = multi_sketch.get_stats()
    print(f"\nSketch statistics:")
    print(f"  Columns: {stats['num_columns']}")
    print(f"  Sketch memory: {stats['total_sketch_memory_mb']:.1f} MB")
    print(f"  Base memory: {stats['total_base_memory_mb']:.1f} MB")
    print(f"  Compression: {stats['total_base_memory_mb']/stats['total_sketch_memory_mb']:.1f}x")
    
    # Test queries with varying predicate counts
    test_cases = [
        {
            'name': '2-Column Query',
            'query': ConjunctiveQuery([
                ('l_shipdate', 'between', 757382400, 788918400),  # 1994
                ('l_discount', 'between', 0.05, 0.07)
            ])
        },
        {
            'name': '3-Column Query (TPC-H Q6 pattern)',
            'query': ConjunctiveQuery([
                ('l_shipdate', 'between', 757382400, 788918400),  # 1994
                ('l_discount', 'between', 0.05, 0.07),
                ('l_quantity', '<', 24.0)
            ])
        },
        {
            'name': '3-Column Query (Highly Selective)',
            'query': ConjunctiveQuery([
                ('l_shipdate', '=', 757382400),  # Specific date
                ('l_discount', '=', 0.05),
                ('l_quantity', '=', 25.0)
            ])
        }
    ]
    
    print("\n" + "="*70)
    print("TESTING QUERIES")
    print("="*70)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"Test {i}: {test_case['name']}")
        print(f"{'='*70}")
        
        query = test_case['query']
        print(f"Query: {query}")
        
        # Ground truth (full scan)
        print("\nComputing ground truth...")
        truth_start = time.time()
        
        if len(query.predicates) == 2:
            truth = (
                (data['l_shipdate'] >= query.predicates[0][2]) & 
                (data['l_shipdate'] <= query.predicates[0][3]) &
                (data['l_discount'] >= query.predicates[1][2]) & 
                (data['l_discount'] <= query.predicates[1][3])
            )
        elif len(query.predicates) == 3:
            if query.predicates[0][1] == 'between':
                truth = (
                    (data['l_shipdate'] >= query.predicates[0][2]) & 
                    (data['l_shipdate'] <= query.predicates[0][3]) &
                    (data['l_discount'] >= query.predicates[1][2]) & 
                    (data['l_discount'] <= query.predicates[1][3]) &
                    (data['l_quantity'] < query.predicates[2][2])
                )
            else:  # Equality predicates
                truth = (
                    (data['l_shipdate'] == query.predicates[0][2]) &
                    (data['l_discount'] == query.predicates[1][2]) &
                    (data['l_quantity'] == query.predicates[2][2])
                )
        
        truth_time = time.time() - truth_start
        actual_matches = np.sum(truth)
        selectivity = actual_matches / num_rows * 100
        
        print(f"  Ground truth: {actual_matches:,} matches ({selectivity:.3f}%)")
        print(f"  Full scan time: {truth_time*1000:.2f}ms")
        
        # Coordinated approach (WITH intersection)
        print("\n--- COORDINATED (With Intersection) ---")
        result_coord = multi_sketch.query_conjunctive(query)
        
        coord_correct = np.array_equal(result_coord.result_bitvector, truth)
        coord_total_time = (result_coord.sketch_time_ms + 
                           result_coord.intersection_time_ms + 
                           result_coord.refinement_time_ms)
        
        print(f"  Matches: {result_coord.num_matches:,}")
        print(f"  Total candidates (sum across sketches): {result_coord.total_candidates:,}")
        print(f"  Final candidates (after intersection): {result_coord.final_candidates:,}")
        print(f"  Base accesses: {result_coord.base_accesses:,} ({result_coord.base_accesses/num_rows*100:.4f}%)")
        print(f"  Timing breakdown:")
        print(f"    Sketch queries: {result_coord.sketch_time_ms:.2f}ms")
        print(f"    Intersection: {result_coord.intersection_time_ms:.2f}ms")
        print(f"    Refinement: {result_coord.refinement_time_ms:.2f}ms")
        print(f"    Total: {coord_total_time:.2f}ms")
        print(f"  Correct: {coord_correct}")
        
        # Naïve approach (WITHOUT intersection)
        print("\n--- NAÏVE (Without Intersection) ---")
        result_naive = multi_sketch.query_naive(query)
        
        naive_correct = np.array_equal(result_naive.result_bitvector, truth)
        
        print(f"  Matches: {result_naive.num_matches:,}")
        print(f"  Base accesses: {result_naive.base_accesses:,} ({result_naive.base_accesses/num_rows*100:.4f}%)")
        print(f"  Time: {result_naive.sketch_time_ms:.2f}ms")
        print(f"  Correct: {naive_correct}")
        
        # Comparison
        print("\n--- IMPROVEMENT ---")
        if result_naive.base_accesses > 0:
            reduction_pct = ((result_naive.base_accesses - result_coord.base_accesses) / 
                            result_naive.base_accesses * 100)
            reduction_factor = result_naive.base_accesses / max(result_coord.base_accesses, 1)
            
            print(f"  Base access reduction: {reduction_pct:.2f}%")
            print(f"  Reduction factor: {reduction_factor:.1f}x")
            print(f"  Pruning efficiency: {(result_coord.total_candidates - result_coord.final_candidates) / result_coord.total_candidates * 100:.2f}%")
        
        if not coord_correct or not naive_correct:
            print("\n⚠️  WARNING: Correctness check failed!")


def test_predicate_count_scaling():
    """
    Test how benefit scales with number of predicates.
    """
    print("\n" + "="*70)
    print("PREDICATE COUNT SCALING ANALYSIS")
    print("="*70)
    
    # Load 4 columns
    print("\nLoading columns...")
    data = {
        'l_orderkey': load_processed_column('l_orderkey'),
        'l_shipdate': load_processed_column('l_shipdate'),
        'l_discount': load_processed_column('l_discount'),
        'l_quantity': load_processed_column('l_quantity')
    }
    
    num_rows = len(data['l_orderkey'])
    print(f"✓ Loaded {num_rows:,} rows")
    
    print("\nBuilding sketches...")
    multi_sketch = MultiColumnSketch(data, num_codes=256)
    
    # Test with increasing predicate counts
    results = []
    
    for num_preds in [1, 2, 3, 4]:
        print(f"\n--- {num_preds}-Predicate Query ---")
        
        if num_preds == 1:
            query = ConjunctiveQuery([
                ('l_discount', '=', 0.05)
            ])
        elif num_preds == 2:
            query = ConjunctiveQuery([
                ('l_discount', '=', 0.05),
                ('l_quantity', '<', 30.0)
            ])
        elif num_preds == 3:
            query = ConjunctiveQuery([
                ('l_discount', '=', 0.05),
                ('l_quantity', '<', 30.0),
                ('l_shipdate', '<', 820454400)  # Before 1996
            ])
        else:  # 4
            query = ConjunctiveQuery([
                ('l_discount', '=', 0.05),
                ('l_quantity', '<', 30.0),
                ('l_shipdate', '<', 820454400),
                ('l_orderkey', '<', 3000000)
            ])
        
        result_coord = multi_sketch.query_conjunctive(query)
        result_naive = multi_sketch.query_naive(query)
        
        reduction = ((result_naive.base_accesses - result_coord.base_accesses) / 
                    result_naive.base_accesses * 100 if result_naive.base_accesses > 0 else 0)
        
        print(f"  Naïve base accesses: {result_naive.base_accesses:,}")
        print(f"  Coordinated base accesses: {result_coord.base_accesses:,}")
        print(f"  Reduction: {reduction:.2f}%")
        
        results.append({
            'predicates': num_preds,
            'naive': result_naive.base_accesses,
            'coordinated': result_coord.base_accesses,
            'reduction_pct': reduction
        })
    
    print("\n" + "="*70)
    print("SUMMARY: How Benefit Scales with Predicate Count")
    print("="*70)
    print(f"{'Predicates':<12} {'Naïve':<15} {'Coordinated':<15} {'Reduction':<12}")
    print("-"*70)
    for r in results:
        print(f"{r['predicates']:<12} {r['naive']:<15,} {r['coordinated']:<15,} {r['reduction_pct']:<12.1f}%")


if __name__ == "__main__":
    test_tpch_q6_pattern()
    test_predicate_count_scaling()