"""
Single-column sketch implementation based on Hentschel et al. (SIGMOD '18).

A column sketch maps each row's base value to a small fixed-width code (1-2 bytes)
stored in an auxiliary sketched column. Queries scan the compact sketched column
first and only access base data for rows whose codes match predicate endpoints.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class SketchStats:
    """Stats collected during sketch construction and querying"""
    num_unique_codes: int
    num_nonunique_codes: int
    sample_size: int
    codes_per_value: Dict[int, int]  # code -> count of values mapped to it
    

class ColumnSketch:
    """
    Per-row column sketch with lossy compression.
    
    Attributes:
        base_column: Original data column (NumPy array)
        sketched_column: Auxiliary column of codes (NumPy uint8 array)
        compression_map: Function mapping values -> codes
        code_info: Dictionary tracking which codes are unique
    """
    
    def __init__(self, base_column: np.ndarray, num_codes: int = 256, sample_rate: float = 0.01):
        """
        Build a column sketch from base data.
        
        Args:
            base_column: Original column data (int or float)
            num_codes: Number of sketch codes (default 256 for 1-byte codes)
            sample_rate: Proportion of data to sample for histogram (default 1%)
        """
        self.base_column = base_column
        self.num_rows = len(base_column)
        self.num_codes = num_codes
        self.sample_rate = sample_rate
        
        # Will be populated during build
        self.sketched_column: Optional[np.ndarray] = None
        self.compression_map: Optional[np.ndarray] = None  # Array of endpoint values
        self.unique_codes: Optional[np.ndarray] = None  # Boolean array marking unique codes
        self.stats: Optional[SketchStats] = None
        
        # Build the sketch
        self._build_sketch()
    
    def _build_sketch(self):
        print(f"Building sketch: {self.num_rows:,} rows, {self.num_codes} codes...")

        # --- Step 1: Low Cardinality Fast Path ---
        unique_vals = np.unique(self.base_column)
        if len(unique_vals) <= self.num_codes:
            print(f"  Low cardinality ({len(unique_vals)} values) → direct mapping")
            self._build_direct_map(unique_vals)
            return

        # --- Step 2: Sample & Equi-Depth ---
        sample_size = max(int(self.num_rows * self.sample_rate), 10000)
        sample_idx = np.random.choice(self.num_rows, sample_size, replace=False)
        samples = np.sort(self.base_column[sample_idx])

        # --- Step 3: Frequent Values ---
        vals, counts = np.unique(samples, return_counts=True)
        threshold = len(samples) // self.num_codes
        frequent = vals[counts > threshold]

        print(f"  {len(frequent)} frequent values (>{threshold} in sample)")

        # --- Step 4: Compression Map ---
        self.compression_map = np.zeros(self.num_codes, dtype=np.float64)
        self.unique_codes = np.zeros(self.num_codes, dtype=bool)

        # Assign unique codes (gapped)
        for i, val in enumerate(frequent):
            if i * 2 + 1 < self.num_codes:
                code = i * 2 + 1
                self.compression_map[code] = val
                self.unique_codes[code] = True

        # Remove frequent values
        mask = np.isin(samples, frequent, invert=True)
        remaining = samples[mask]

        # Equi-depth partitions
        non_unique_codes = [c for c in range(self.num_codes) if not self.unique_codes[c]]
        if len(remaining) > 0 and len(non_unique_codes) > 0:
            per_bin = len(remaining) // len(non_unique_codes)
            for i, code in enumerate(non_unique_codes):
                if i < len(non_unique_codes) - 1:
                    self.compression_map[code] = remaining[(i+1) * per_bin - 1]
                else:
                    self.compression_map[code] = remaining[-1]

        # Ensure monotonic
        self.compression_map = np.maximum.accumulate(self.compression_map)

        # --- Step 5: Encode ---
        self.sketched_column = self._encode_values(self.base_column)

        # --- Stats ---
        codes, counts = np.unique(self.sketched_column, return_counts=True)
        self.stats = SketchStats(
            num_unique_codes=int(self.unique_codes.sum()),
            num_nonunique_codes=self.num_codes - int(self.unique_codes.sum()),
            sample_size=sample_size,
            codes_per_value=dict(zip(codes, counts))
        )
        print(f"  Sketch built: {self.stats.num_unique_codes} unique, {self.stats.num_nonunique_codes} non-unique")

    def _build_direct_map(self, unique_vals):
        sorted_vals = np.sort(unique_vals)
        self.compression_map = np.full(self.num_codes, sorted_vals[-1], dtype=np.float64)
        self.unique_codes = np.zeros(self.num_codes, dtype=bool)

        for i, val in enumerate(sorted_vals):
            if i < self.num_codes:
                self.compression_map[i] = val
                self.unique_codes[i] = True

        self.compression_map = np.maximum.accumulate(self.compression_map)
        self.sketched_column = self._encode_values(self.base_column)

        self.stats = SketchStats(
            num_unique_codes=len(sorted_vals),
            num_nonunique_codes=0,
            sample_size=self.num_rows,
            codes_per_value={}
        )

    def _encode_values(self, values: np.ndarray) -> np.ndarray:
        """
        Map values to sketch codes using compression map.
        
        For each value, find the code c where:
        - compression_map[c-1] < value <= compression_map[c] (if c > 0)
        - OR value <= compression_map[0] (if c == 0)
        
        Args:
            values: Array of base values to encode
        
        Returns:
            Array of codes (uint8)
        """
        # searchsorted with side='right' gives us the bin
        # where compression_map[c-1] < value <= compression_map[c]
        codes = np.searchsorted(self.compression_map, values, side='right')
        
        # Handle edge case: values larger than max in map
        codes = np.minimum(codes, self.num_codes - 1)
        
        return codes.astype(np.uint8)
    
    def query_equals(self, value) -> Tuple[np.ndarray, int]:
        """Execute equality predicate: WHERE column = value"""
        target_code = self._encode_values(np.array([value]))[0]
        
        # Scan sketched column
        candidate_mask = (self.sketched_column == target_code)
        
        # If unique code, done
        if self.unique_codes[target_code]:
            return candidate_mask, 0
        
        # Vectorized refinement (NO PYTHON LOOP!)
        num_candidates = np.sum(candidate_mask)
        result = candidate_mask & (self.base_column == value)
        
        return result, num_candidates


    def query_less_than(self, value) -> Tuple[np.ndarray, int]:
        """Execute range predicate: WHERE column < value"""
        target_code = self._encode_values(np.array([value]))[0]
        
        # Definite matches
        definite_mask = self.sketched_column < target_code
        
        # Candidates needing check
        candidate_mask = self.sketched_column == target_code
        num_candidates = np.sum(candidate_mask)
        
        # Vectorized refinement
        result = definite_mask | (candidate_mask & (self.base_column < value))
        
        return result, num_candidates


    def query_between(self, low_value, high_value) -> Tuple[np.ndarray, int]:
        """Execute range predicate: WHERE low_value <= column <= high_value"""
        low_code = self._encode_values(np.array([low_value]))[0]
        high_code = self._encode_values(np.array([high_value]))[0]
        
        # Definite matches
        definite_mask = (self.sketched_column > low_code) & (self.sketched_column < high_code)
        
        # Boundary candidates
        candidate_mask = (self.sketched_column == low_code) | (self.sketched_column == high_code)
        num_candidates = np.sum(candidate_mask)
        
        # Vectorized refinement
        boundary_check = (self.base_column >= low_value) & (self.base_column <= high_value)
        result = definite_mask | (candidate_mask & boundary_check)
        
        return result, num_candidates
    
    def get_stats(self) -> Dict:
        """Return statistics about the sketch"""
        return {
            'num_rows': self.num_rows,
            'num_codes': self.num_codes,
            'num_unique_codes': self.stats.num_unique_codes,
            'num_nonunique_codes': self.stats.num_nonunique_codes,
            'sample_size': self.stats.sample_size,
            'memory_base_mb': self.base_column.nbytes / 1e6,
            'memory_sketch_mb': self.sketched_column.nbytes / 1e6,
            'compression_ratio': self.base_column.nbytes / self.sketched_column.nbytes
        }


# Test function
def test_column_sketch():
    """Test column sketch on sample data"""
    print("=== TESTING COLUMN SKETCH ===\n")
    
    # Generate synthetic data
    np.random.seed(42)
    n = 100000
    
    # Uniform data
    data = np.random.randint(0, 10000, size=n)
    
    print("Test 1: Uniform data")
    print(f"  Data: {n:,} values, range [{data.min()}, {data.max()}]")
    
    # Build sketch
    sketch = ColumnSketch(data, num_codes=256)
    
    # Show stats
    stats = sketch.get_stats()
    print(f"\nSketch statistics:")
    for key, val in stats.items():
        print(f"  {key}: {val}")
    
    # Test queries
    print("\n--- Testing Queries ---")
    
    # Equality query
    test_value = 5000
    result, base_accesses = sketch.query_equals(test_value)
    actual_count = np.sum(data == test_value)
    sketch_count = np.sum(result)
    
    print(f"\nQuery: WHERE col = {test_value}")
    print(f"  Actual matches: {actual_count}")
    print(f"  Sketch returned: {sketch_count}")
    print(f"  Base accesses: {base_accesses} ({base_accesses/n*100:.2f}% of data)")
    print(f"  Correct: {sketch_count == actual_count}")
    
    # Range query
    result, base_accesses = sketch.query_less_than(5000)
    actual_count = np.sum(data < 5000)
    sketch_count = np.sum(result)
    
    print(f"\nQuery: WHERE col < 5000")
    print(f"  Actual matches: {actual_count}")
    print(f"  Sketch returned: {sketch_count}")
    print(f"  Base accesses: {base_accesses} ({base_accesses/n*100:.2f}% of data)")
    print(f"  Correct: {sketch_count == actual_count}")
    
    # Between query
    result, base_accesses = sketch.query_between(3000, 7000)
    actual_count = np.sum((data >= 3000) & (data <= 7000))
    sketch_count = np.sum(result)
    
    print(f"\nQuery: WHERE col BETWEEN 3000 AND 7000")
    print(f"  Actual matches: {actual_count}")
    print(f"  Sketch returned: {sketch_count}")
    print(f"  Base accesses: {base_accesses} ({base_accesses/n*100:.2f}% of data)")
    print(f"  Correct: {sketch_count == actual_count}")


if __name__ == "__main__":
    test_column_sketch()