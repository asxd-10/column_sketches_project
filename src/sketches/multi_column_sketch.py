"""
Multi-column sketch coordinator for conjunctive predicates.

Coordinates independent per-row sketches across multiple columns,
using bitvector intersection to minimize base data accesses.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time, sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.sketches.column_sketch import ColumnSketch
from src.utils.data_loader import load_processed_column

@dataclass
class ConjunctiveQuery:
    """Represents a multi-column conjunctive query"""
    predicates: List[Tuple[str, str, ...]]  # [(column, op, value(s)), ...]
    
    def __str__(self):
        parts = []
        for pred in self.predicates:
            if len(pred) == 3:
                col, op, val = pred
                if op == '=':
                    parts.append(f"{col} = {val}")
                elif op == '<':
                    parts.append(f"{col} < {val}")
                elif op == '>':
                    parts.append(f"{col} > {val}")
            elif len(pred) == 4:
                col, op, low, high = pred
                if op == 'between':
                    parts.append(f"{low} <= {col} <= {high}")
        return " AND ".join(parts)


@dataclass
class QueryResult:
    """Results from executing a conjunctive query"""
    result_bitvector: np.ndarray
    num_matches: int
    total_candidates: int  # Before intersection
    final_candidates: int  # After intersection
    base_accesses: int
    sketch_time_ms: float
    intersection_time_ms: float
    refinement_time_ms: float
    # sketch_candidates_sum: int  # Sum of candidates from each sketch
    # intersection_candidates: int  # After intersection (what you actually check)



class MultiColumnSketch:
    """
    Coordinator for multiple independent column sketches.
    
    Handles conjunctive queries by:
    1. Evaluating each predicate on its sketch independently
    2. Intersecting candidate bitvectors
    3. Checking base data only for rows in intersection
    """
    
    def __init__(self, 
                 base_data: Dict[str, np.ndarray],
                 num_codes: int = 256):
        """
        Build sketches for multiple columns.
        
        Args:
            base_data: Dictionary mapping column names to NumPy arrays
            num_codes: Number of codes per sketch (default 256 for 1-byte)
        """
        self.base_data = base_data
        self.num_codes = num_codes
        self.num_rows = len(next(iter(base_data.values())))
        
        # Verify all columns have same length
        for col_name, col_data in base_data.items():
            if len(col_data) != self.num_rows:
                raise ValueError(f"Column {col_name} has {len(col_data)} rows, expected {self.num_rows}")
        
        # Build sketch for each column
        print(f"\nBuilding sketches for {len(base_data)} columns...")
        self.sketches: Dict[str, ColumnSketch] = {}
        
        for col_name, col_data in base_data.items():
            print(f"\n  Building sketch: {col_name}")
            self.sketches[col_name] = ColumnSketch(col_data, num_codes=num_codes)
    
    def query_conjunctive(self, query: ConjunctiveQuery) -> QueryResult:
        """
        Execute conjunctive query using sketch coordination.
        
        Strategy:
        1. Query each sketch independently to get candidate bitvectors
        2. Intersect all bitvectors to get final candidates
        3. Check base data only for intersection survivors
        
        Args:
            query: ConjunctiveQuery with predicates
        
        Returns:
            QueryResult with timing breakdown
        """
        start_time = time.time()
        
        # Step 1: Query each sketch independently
        candidate_bitvectors = []
        individual_candidates = []
        total_base_accesses_per_sketch = []
        
        for pred in query.predicates:
            col_name = pred[0]
            op = pred[1]
            
            if col_name not in self.sketches:
                raise ValueError(f"No sketch for column: {col_name}")
            
            sketch = self.sketches[col_name]
            
            # Execute appropriate query
            if op == '=' and len(pred) == 3:
                _, value = pred[1], pred[2]
                bitvector, base_accesses = sketch.query_equals(value)
            elif op == '<' and len(pred) == 3:
                _, value = pred[1], pred[2]
                bitvector, base_accesses = sketch.query_less_than(value)
            elif op == '>' and len(pred) == 3:
                _, value = pred[1], pred[2]
                # Implement as NOT (col <= value)
                less_eq, _ = sketch.query_less_than(value)
                eq, _ = sketch.query_equals(value)
                bitvector = ~(less_eq | eq)
                base_accesses = 0  # Approximate
            elif op == 'between' and len(pred) == 4:
                _, _, low, high = pred
                bitvector, base_accesses = sketch.query_between(low, high)
            else:
                raise ValueError(f"Unsupported predicate: {pred}")
            
            candidate_bitvectors.append(bitvector)
            individual_candidates.append(np.sum(bitvector))
            total_base_accesses_per_sketch.append(base_accesses)
        
        sketch_time = time.time() - start_time
        
        # Step 2: Intersect all candidate bitvectors
        intersection_start = time.time()
        
        if len(candidate_bitvectors) == 1:
            intersection = candidate_bitvectors[0]
        else:
            # Bitwise AND across all bitvectors
            intersection = candidate_bitvectors[0].copy()
            for bv in candidate_bitvectors[1:]:
                intersection &= bv
        
        final_candidates = np.sum(intersection)
        intersection_time = time.time() - intersection_start
        
        # Step 3: Refine using base data
        # Check if ALL predicates are satisfied for intersection survivors
        refinement_start = time.time()
        
        result = intersection.copy()
        
        # Vectorized check for all predicates (optimized: check only candidates, no unnecessary copying)
        for pred in query.predicates:
            # Early termination if no candidates left
            if not result.any():
                break
                
            # Get current candidate indices (only where result is True)
            candidate_indices = np.where(result)[0]
            
            col_name = pred[0]
            op = pred[1]
            base_col = self.base_data[col_name]
            
            if op == '=' and len(pred) == 3:
                value = pred[2]
                # Check only candidates, update result in-place
                predicate_check = (base_col[candidate_indices] == value)
                result[candidate_indices] &= predicate_check
                
            elif op == '<' and len(pred) == 3:
                value = pred[2]
                predicate_check = (base_col[candidate_indices] < value)
                result[candidate_indices] &= predicate_check
                
            elif op == '>' and len(pred) == 3:
                value = pred[2]
                predicate_check = (base_col[candidate_indices] > value)
                result[candidate_indices] &= predicate_check
                
            elif op == 'between' and len(pred) == 4:
                low, high = pred[2], pred[3]
                predicate_check = (base_col[candidate_indices] >= low) & (base_col[candidate_indices] <= high)
                result[candidate_indices] &= predicate_check
        
        num_matches = np.sum(result)
        refinement_time = time.time() - refinement_start
        
        return QueryResult(
            result_bitvector=result,
            num_matches=num_matches,
            total_candidates=sum(individual_candidates),
            final_candidates=final_candidates,
            base_accesses=final_candidates,  # We check base for all intersection survivors
            sketch_time_ms=sketch_time * 1000,
            intersection_time_ms=intersection_time * 1000,
            refinement_time_ms=refinement_time * 1000
        )
    
    def query_naive(self, query: ConjunctiveQuery) -> QueryResult:
        """
        Execute conjunctive query WITHOUT intersection (baseline).
        
        Strategy:
        1. Query each sketch independently
        2. Check base data for EACH sketch's candidates (no intersection)
        3. Combine results with AND
        
        This simulates the naïve approach of evaluating predicates separately.
        """
        start_time = time.time()
        
        # Initialize result as all True
        result = np.ones(self.num_rows, dtype=bool)
        
        total_candidates = 0
        total_base_accesses = 0
        
        for pred in query.predicates:
            col_name = pred[0]
            op = pred[1]
            
            sketch = self.sketches[col_name]
            base_col = self.base_data[col_name]
            
            # Query sketch
            if op == '=' and len(pred) == 3:
                value = pred[2]
                candidates, base_accesses = sketch.query_equals(value)
            elif op == '<' and len(pred) == 3:
                value = pred[2]
                candidates, base_accesses = sketch.query_less_than(value)
            elif op == '>' and len(pred) == 3:
                value = pred[2]
                less_eq, _ = sketch.query_less_than(value)
                eq, _ = sketch.query_equals(value)
                candidates = ~(less_eq | eq)
                base_accesses = 0
            elif op == 'between' and len(pred) == 4:
                low, high = pred[2], pred[3]
                candidates, base_accesses = sketch.query_between(low, high)
            
            # For naïve: Check base for ALL candidates (no intersection first)
            candidate_indices = np.where(candidates)[0]
            total_candidates += len(candidate_indices)
            
            # Check each candidate in base data
            predicate_result = np.zeros(self.num_rows, dtype=bool)
            
            if op == '=' and len(pred) == 3:
                value = pred[2]
                predicate_result[candidate_indices] = (base_col[candidate_indices] == value)
            elif op == '<' and len(pred) == 3:
                value = pred[2]
                predicate_result[candidate_indices] = (base_col[candidate_indices] < value)
            elif op == '>' and len(pred) == 3:
                value = pred[2]
                predicate_result[candidate_indices] = (base_col[candidate_indices] > value)
            elif op == 'between' and len(pred) == 4:
                low, high = pred[2], pred[3]
                predicate_result[candidate_indices] = (
                    (base_col[candidate_indices] >= low) & 
                    (base_col[candidate_indices] <= high)
                )
            
            # AND with accumulated result
            result &= predicate_result
            total_base_accesses += len(candidate_indices)
        
        total_time = time.time() - start_time
        
        return QueryResult(
            result_bitvector=result,
            num_matches=np.sum(result),
            total_candidates=total_candidates,
            final_candidates=total_candidates,  # No intersection
            base_accesses=total_base_accesses,
            sketch_time_ms=total_time * 1000,
            intersection_time_ms=0.0,  # No intersection in naïve
            refinement_time_ms=0.0
        )
    
    def get_stats(self) -> Dict:
        """Return statistics about the multi-column sketch"""
        stats = {
            'num_rows': self.num_rows,
            'num_columns': len(self.sketches),
            'columns': list(self.sketches.keys()),
            'total_sketch_memory_mb': sum(
                s.sketched_column.nbytes for s in self.sketches.values()
            ) / 1e6,
            'total_base_memory_mb': sum(
                self.base_data[col].nbytes for col in self.sketches.keys()
            ) / 1e6
        }
        
        # Per-column stats
        for col_name, sketch in self.sketches.items():
            col_stats = sketch.get_stats()
            stats[f'{col_name}_unique_codes'] = col_stats['num_unique_codes']
            stats[f'{col_name}_compression'] = col_stats['compression_ratio']
        
        return stats
    
    def estimate_selectivity(self, column: str, predicate) -> float:
        """
        Estimate selectivity of a predicate using sketch statistics.
        
        Args:
            column: Column name
            predicate: Tuple like ('=', value) or ('between', low, high)
        
        Returns:
            Estimated selectivity (0-1)
        """
        sketch = self.sketches[column]
        op = predicate[0]
        
        if op == '=':
            value = predicate[1]
            code = sketch._encode_values(np.array([value]))[0]
            
            # Direct count from sketched column
            count = np.sum(sketch.sketched_column == code)
            
            # For unique codes, this is exact
            # For non-unique codes, this is an upper bound
            return count / self.num_rows
            
        elif op == '<':
            value = predicate[1]
            code = sketch._encode_values(np.array([value]))[0]
            
            # Count all sketched values < code
            count = np.sum(sketch.sketched_column < code)
            
            # Add boundary candidates (might qualify)
            count += np.sum(sketch.sketched_column == code)
            
            return count / self.num_rows
            
        elif op == 'between':
            low, high = predicate[1], predicate[2]
            low_code = sketch._encode_values(np.array([low]))[0]
            high_code = sketch._encode_values(np.array([high]))[0]
            
            # Count sketched values in range
            count = np.sum((sketch.sketched_column >= low_code) & 
                        (sketch.sketched_column <= high_code))
            
            return count / self.num_rows
        
        return 1.0  # Conservative default



    def query_conjunctive_ordered(self, query: ConjunctiveQuery) -> QueryResult:
        """
        Execute conjunctive query with OPTIMIZED predicate ordering.
        
        Tracks cumulative work at each intersection step.
        """
        start_time = time.time()
        
        # Step 1: Estimate selectivity for each predicate
        pred_selectivities = []
        for pred in query.predicates:
            col_name = pred[0]
            op = pred[1]
            
            if op == '=' and len(pred) == 3:
                sel = self.estimate_selectivity(col_name, ('=', pred[2]))
            elif op == '<' and len(pred) == 3:
                sel = self.estimate_selectivity(col_name, ('<', pred[2]))
            elif op == 'between' and len(pred) == 4:
                sel = self.estimate_selectivity(col_name, ('between', pred[2], pred[3]))
            else:
                sel = 1.0
            
            pred_selectivities.append((sel, pred))
        
        # Step 2: Sort by selectivity (ascending = most selective first)
        sorted_preds = sorted(pred_selectivities, key=lambda x: x[0])
        ordered_predicates = [pred for _, pred in sorted_preds]
        
        # Step 3: Progressive intersection with work tracking
        intersection = None
        cumulative_work = 0  # NEW: Track work at each step
        
        for i, pred in enumerate(ordered_predicates):
            col_name = pred[0]
            op = pred[1]
            
            sketch = self.sketches[col_name]
            
            # Execute query on sketch
            if op == '=' and len(pred) == 3:
                bitvector, _ = sketch.query_equals(pred[2])
            elif op == '<' and len(pred) == 3:
                bitvector, _ = sketch.query_less_than(pred[2])
            elif op == 'between' and len(pred) == 4:
                bitvector, _ = sketch.query_between(pred[2], pred[3])
            else:
                bitvector = np.ones(self.num_rows, dtype=bool)
            
            # Progressive intersection
            if intersection is None:
                intersection = bitvector.copy()
            else:
                intersection &= bitvector
            
            # Track work: candidates surviving after this intersection
            remaining = np.sum(intersection)
            cumulative_work += remaining
            
            # Early termination
            if remaining == 0:
                break
        
        sketch_time = time.time() - start_time
        
        # Final intersection
        intersection_start = time.time()
        final_candidates = np.sum(intersection)
        intersection_time = time.time() - intersection_start
        
        # Refinement
        refinement_start = time.time()
        result = intersection.copy()
        
        # Vectorized check for all predicates (optimized: check only candidates, no unnecessary copying)
        for pred in query.predicates:
            # Early termination if no candidates left
            if not result.any():
                break
                
            # Get current candidate indices (only where result is True)
            candidate_indices = np.where(result)[0]
            
            col_name = pred[0]
            op = pred[1]
            base_col = self.base_data[col_name]
            
            if op == '=' and len(pred) == 3:
                predicate_check = (base_col[candidate_indices] == pred[2])
                result[candidate_indices] &= predicate_check
            elif op == '<' and len(pred) == 3:
                predicate_check = (base_col[candidate_indices] < pred[2])
                result[candidate_indices] &= predicate_check
            elif op == 'between' and len(pred) == 4:
                predicate_check = (base_col[candidate_indices] >= pred[2]) & (base_col[candidate_indices] <= pred[3])
                result[candidate_indices] &= predicate_check
        
        refinement_time = time.time() - refinement_start
        
        return QueryResult(
            result_bitvector=result,
            num_matches=np.sum(result),
            total_candidates=cumulative_work,  # CHANGED: Now tracks progressive work
            final_candidates=final_candidates,
            base_accesses=final_candidates,
            sketch_time_ms=sketch_time * 1000,
            intersection_time_ms=intersection_time * 1000,
            refinement_time_ms=refinement_time * 1000
        )



# Test function
def test_multi_column():
    """Test multi-column sketch on synthetic data"""
    print("=== TESTING MULTI-COLUMN SKETCH ===\n")
    
    # Generate synthetic data (3 columns)
    np.random.seed(42)
    n = 100000
    
    data = {
        'col1': np.random.randint(0, 1000, size=n),
        'col2': np.random.randint(0, 100, size=n),
        'col3': np.random.randint(0, 50, size=n)
    }
    
    print(f"Generated data: {n:,} rows, {len(data)} columns")
    
    # Build multi-column sketch
    multi_sketch = MultiColumnSketch(data, num_codes=256)
    
    # Show stats
    stats = multi_sketch.get_stats()
    print(f"\nMulti-column sketch stats:")
    print(f"  Total sketch memory: {stats['total_sketch_memory_mb']:.2f} MB")
    print(f"  Total base memory: {stats['total_base_memory_mb']:.2f} MB")
    
    # Test query: WHERE col1 = 500 AND col2 < 50 AND col3 BETWEEN 20 AND 30
    query = ConjunctiveQuery([
        ('col1', '=', 500),
        ('col2', '<', 50),
        ('col3', 'between', 20, 30)
    ])
    
    print(f"\n--- Testing Query ---")
    print(f"Query: {query}")
    
    # Ground truth
    truth = (data['col1'] == 500) & (data['col2'] < 50) & (data['col3'] >= 20) & (data['col3'] <= 30)
    actual_matches = np.sum(truth)
    
    # Coordinated approach (with intersection)
    result_coord = multi_sketch.query_conjunctive(query)
    
    # Naïve approach (without intersection)
    result_naive = multi_sketch.query_naive(query)
    
    # Compare
    print(f"\n=== COORDINATED (WITH INTERSECTION) ===")
    print(f"  Matches: {result_coord.num_matches}")
    print(f"  Total candidates (before intersection): {result_coord.total_candidates:,}")
    print(f"  Final candidates (after intersection): {result_coord.final_candidates:,}")
    print(f"  Base accesses: {result_coord.base_accesses:,} ({result_coord.base_accesses/n*100:.3f}%)")
    print(f"  Time: {result_coord.sketch_time_ms + result_coord.intersection_time_ms + result_coord.refinement_time_ms:.2f}ms")
    print(f"  Correct: {np.array_equal(result_coord.result_bitvector, truth)}")
    
    print(f"\n=== NAÏVE (WITHOUT INTERSECTION) ===")
    print(f"  Matches: {result_naive.num_matches}")
    print(f"  Base accesses: {result_naive.base_accesses:,} ({result_naive.base_accesses/n*100:.3f}%)")
    print(f"  Time: {result_naive.sketch_time_ms:.2f}ms")
    print(f"  Correct: {np.array_equal(result_naive.result_bitvector, truth)}")
    
    print(f"\n=== IMPROVEMENT ===")
    base_access_reduction = (result_naive.base_accesses - result_coord.base_accesses) / result_naive.base_accesses * 100
    print(f"  Base access reduction: {base_access_reduction:.1f}%")
    print(f"  Reduction factor: {result_naive.base_accesses / result_coord.base_accesses:.1f}x")
    
    print(f"\nActual matches: {actual_matches}")


if __name__ == "__main__":
    test_multi_column()