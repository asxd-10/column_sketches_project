"""
Single-column sketch implementation based on Hentschel paper (SIGMOD '18).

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
        sketched_column: Auxiliary column of codes (NumPy uint8/uint16 array)
        compression_map: Array mapping code indices to max values
        unique_codes: Boolean array marking which codes are unique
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
        self.compression_map: Optional[np.ndarray] = None
        self.unique_codes: Optional[np.ndarray] = None
        self.stats: Optional[SketchStats] = None
        
        # Build the sketch
        self._build_sketch()
    
    def _build_sketch(self):
        """Build sketch using equi-depth histogram with unique codes for frequent values"""
        print(f"Building sketch: {self.num_rows:,} rows, {self.num_codes} codes")

        # Determine sketch dtype
        if self.num_codes <= 256:
            self.sketch_dtype = np.uint8
        elif self.num_codes <= 65536:
            self.sketch_dtype = np.uint16
        else:
            raise ValueError(f"num_codes={self.num_codes} too large (max 65536)")

        # Use same dtype as base column for compression map (precision safety)
        map_dtype = self.base_column.dtype if self.base_column.dtype in [np.int32, np.int64, np.float32, np.float64] else np.float64

        # Low Cardinality Fast Path
        unique_vals = np.unique(self.base_column)
        if len(unique_vals) <= self.num_codes:
            print(f"  Low cardinality ({len(unique_vals)} values) → direct mapping")
            self._build_direct_map(unique_vals)
            return

        # Sample data
        sample_size = max(int(self.num_rows * self.sample_rate), 10000)
        sample_idx = np.random.choice(self.num_rows, min(sample_size, self.num_rows), replace=False)
        samples = np.sort(self.base_column[sample_idx])

        # Identify frequent values (appear > 1/num_codes of sample)
        vals, counts = np.unique(samples, return_counts=True)
        threshold = len(samples) // self.num_codes
        freq_mask = counts > threshold
        frequent_vals = vals[freq_mask]
        
        # Sort frequent values by frequency (descending) for best code assignment
        freq_counts = counts[freq_mask]
        freq_order = np.argsort(-freq_counts)
        frequent_vals = frequent_vals[freq_order]

        print(f"  {len(frequent_vals)} frequent values (>{threshold} in sample)")

        # Initialize structures
        self.compression_map = np.zeros(self.num_codes, dtype=np.float64)
        self.unique_codes = np.zeros(self.num_codes, dtype=bool)

        # Assign unique codes CONSECUTIVELY
        num_unique = min(len(frequent_vals), self.num_codes // 2)  # Reserve space for non-unique
        
        # Only assign unique codes to first num_unique frequent values
        frequent_vals_assigned = frequent_vals[:num_unique]
        
        for i in range(num_unique):
            self.compression_map[i] = frequent_vals_assigned[i]
            self.unique_codes[i] = True

        # Remove ONLY assigned frequent values from samples for non-unique code assignment
        # (Keep unassigned frequent values in equi-depth binning for proper code assignment)
        mask = np.isin(samples, frequent_vals_assigned, invert=True)
        remaining_samples = samples[mask]

        # Assign non-unique codes to remaining samples (equi-depth)
        non_unique_codes = list(range(num_unique, self.num_codes))
        
        if len(remaining_samples) > 0 and len(non_unique_codes) > 0:
            per_bin = len(remaining_samples) / len(non_unique_codes)
            
            for i, code in enumerate(non_unique_codes):
                # Each non-unique code gets its bin's max value
                idx = min(int((i + 1) * per_bin) - 1, len(remaining_samples) - 1)
                self.compression_map[code] = remaining_samples[idx]

        # Ensure compression map is monotonically increasing
        # This is safe now because unique codes are consecutive at the start
        self.compression_map = np.maximum.accumulate(self.compression_map)

        # Encode all values
        self.sketched_column = self._encode_values(self.base_column)

        # Collect statistics
        sketch_codes, sketch_counts = np.unique(self.sketched_column, return_counts=True)
        self.stats = SketchStats(
            num_unique_codes=int(self.unique_codes.sum()),
            num_nonunique_codes=self.num_codes - int(self.unique_codes.sum()),
            sample_size=len(samples),
            codes_per_value=dict(zip(sketch_codes, sketch_counts))
        )
        
        print(f"  Sketch built: {self.stats.num_unique_codes} unique, {self.stats.num_nonunique_codes} non-unique")

    def _build_direct_map(self, unique_vals):
        """Build sketch for low-cardinality columns (all unique codes)"""
        sorted_vals = np.sort(unique_vals)
    
        # Use base column dtype for map
        map_dtype = self.base_column.dtype if self.base_column.dtype in [np.int32, np.int64, np.float32, np.float64] else np.float64
        
        # Initialize map with max value
        self.compression_map = np.full(self.num_codes, sorted_vals[-1], dtype=map_dtype)  # ← CHANGED
        self.unique_codes = np.zeros(self.num_codes, dtype=bool)


        # Assign one code per unique value
        for i, val in enumerate(sorted_vals):
            if i < self.num_codes:
                self.compression_map[i] = val
                self.unique_codes[i] = True

        # Ensure monotonic
        self.compression_map = np.maximum.accumulate(self.compression_map)
        
        # Encode
        self.sketched_column = self._encode_values(self.base_column)

        # Stats
        self.stats = SketchStats(
            num_unique_codes=len(sorted_vals),
            num_nonunique_codes=0,
            sample_size=self.num_rows,
            codes_per_value={}
        )

    def _encode_values(self, values: np.ndarray) -> np.ndarray:
        """
        Map values to sketch codes using compression map.
        
        Uses binary search (searchsorted) to find which bin each value belongs to.
        
        Args:
            values: Array of base values to encode
        
        Returns:
            Array of codes (dtype determined by num_codes)
        """
        codes = np.searchsorted(self.compression_map, values, side='right')
        codes = np.minimum(codes, self.num_codes - 1)
        return codes.astype(self.sketch_dtype)
    
    def query_equals(self, value) -> Tuple[np.ndarray, int]:
        """Execute equality predicate: WHERE column = value"""
        target_code = self._encode_values(np.array([value]))[0]
        
        # Get all rows with this code
        candidate_mask = (self.sketched_column == target_code)
        
        # If unique code, no base access needed
        if self.unique_codes[target_code]:
            return candidate_mask, 0
        
        # Non-unique code: refine via base column (vectorized)
        num_candidates = np.sum(candidate_mask)
        result = candidate_mask & (self.base_column == value)
        
        return result, num_candidates

    def query_less_than(self, value) -> Tuple[np.ndarray, int]:
        """Execute range predicate: WHERE column < value"""
        target_code = self._encode_values(np.array([value]))[0]
        
        # Codes < target definitely qualify
        definite_mask = self.sketched_column < target_code
        
        # Code == target might qualify (need base check)
        candidate_mask = self.sketched_column == target_code
        num_candidates = np.sum(candidate_mask)
        
        # Vectorized refinement
        result = definite_mask | (candidate_mask & (self.base_column < value))
        
        return result, num_candidates

    def query_between(self, low_value, high_value) -> Tuple[np.ndarray, int]:
        """Execute range predicate: WHERE low_value <= column <= high_value"""
        low_code = self._encode_values(np.array([low_value]))[0]
        high_code = self._encode_values(np.array([high_value]))[0]
        
        # Codes strictly between boundaries definitely qualify
        definite_mask = (self.sketched_column > low_code) & (self.sketched_column < high_code)
        
        # Boundary codes need base check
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
    
    np.random.seed(42)
    n = 100000
    
    # Test 1: Uniform data
    data = np.random.randint(0, 10000, size=n)
    
    print("Test 1: Uniform data")
    print(f"  Data: {n:,} values, range [{data.min()}, {data.max()}]")
    
    sketch = ColumnSketch(data, num_codes=256)
    
    stats = sketch.get_stats()
    print(f"\nSketch statistics:")
    for key, val in stats.items():
        print(f"  {key}: {val}")
    
    # Test queries
    print("\n--- Testing Queries ---")
    
    test_value = 5000
    result, base_accesses = sketch.query_equals(test_value)
    actual_count = np.sum(data == test_value)
    
    print(f"\nQuery: WHERE col = {test_value}")
    print(f"  Actual matches: {actual_count}")
    print(f"  Sketch returned: {np.sum(result)}")
    print(f"  Base accesses: {base_accesses} ({base_accesses/n*100:.2f}% of data)")
    print(f"  Correct: {np.sum(result) == actual_count}")


if __name__ == "__main__":
    test_column_sketch()