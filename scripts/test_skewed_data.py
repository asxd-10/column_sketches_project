"""
Stretch Goal 3: Robustness to Skewed Data
Tests sketch performance on Zipfian-distributed data
"""

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
from pathlib import Path
from src.sketches.column_sketch import ColumnSketch
import matplotlib.pyplot as plt
import seaborn as sns


def generate_zipf_data(n: int, num_unique: int, alpha: float) -> np.ndarray:
    """
    Generate Zipfian-distributed data.
    
    Args:
        n: Number of rows
        num_unique: Number of unique values
        alpha: Zipf parameter (higher = more skewed)
            alpha=1.0: moderate skew
            alpha=2.0: high skew (80-20 rule)
    
    Returns:
        NumPy array of integers
    """
    # Generate Zipf probabilities
    ranks = np.arange(1, num_unique + 1)
    probs = 1.0 / (ranks ** alpha)
    probs /= probs.sum()
    
    # Sample according to Zipf distribution
    values = np.arange(num_unique)
    data = np.random.choice(values, size=n, p=probs)
    
    return data


def analyze_distribution(data: np.ndarray, name: str):
    """Print distribution statistics"""
    unique, counts = np.unique(data, return_counts=True)
    freqs = counts / len(data) * 100
    
    print(f"\n{name} Distribution:")
    print(f"  Unique values: {len(unique):,}")
    print(f"  Most frequent: {freqs[0]:.2f}%")
    print(f"  Top 10%: {np.sum(freqs[:len(freqs)//10]):.2f}%")
    print(f"  Bottom 50%: {np.sum(freqs[len(freqs)//2:]):.2f}%")


def test_skewed_data():
    """Test sketch on increasingly skewed data"""
    
    print("STRETCH GOAL 3: ROBUSTNESS TO SKEWED DATA")
    
    n = 1_000_000  # 1M rows
    num_unique = 10_000  # 10K unique values
    
    # Test different skew levels
    skew_levels = [
        ('Uniform', 0.0),
        ('Mild Skew', 1.0),
        ('Moderate Skew', 1.5),
        ('High Skew', 2.0),
        ('Extreme Skew', 3.0)
    ]
    
    results = []
    
    for skew_name, alpha in skew_levels:
        print(f"Testing: {skew_name} (alpha={alpha})")
        
        # Generate data
        if alpha == 0.0:
            # Uniform
            data = np.random.randint(0, num_unique, size=n)
        else:
            # Zipfian
            data = generate_zipf_data(n, num_unique, alpha)
        
        # Analyze distribution
        analyze_distribution(data, skew_name)
        
        # Build sketch
        print("\nBuilding sketch...")
        sketch = ColumnSketch(data, num_codes=256)
        stats = sketch.get_stats()
        
        print(f"  Unique codes: {stats['num_unique_codes']}")
        print(f"  Non-unique codes: {stats['num_nonunique_codes']}")
        
        # Test queries on frequent values
        unique, counts = np.unique(data, return_counts=True)
        freq_values = unique[np.argsort(-counts)[:10]]  # Top 10
        
        freq_results = []
        for val in freq_values:
            result, base_accesses = sketch.query_equals(val)
            truth = (data == val)
            correct = np.array_equal(result, truth)
            
            freq_results.append({
                'base_accesses': base_accesses,
                'base_access_rate': base_accesses / n,
                'correct': correct
            })
        
        df_freq = pd.DataFrame(freq_results)
        avg_freq_access = df_freq['base_access_rate'].mean() * 100
        
        # Test queries on rare values
        rare_values = unique[np.argsort(counts)[:10]]  # Bottom 10
        
        rare_results = []
        for val in rare_values:
            result, base_accesses = sketch.query_equals(val)
            truth = (data == val)
            correct = np.array_equal(result, truth)
            
            rare_results.append({
                'base_accesses': base_accesses,
                'base_access_rate': base_accesses / n,
                'correct': correct
            })
        
        df_rare = pd.DataFrame(rare_results)
        avg_rare_access = df_rare['base_access_rate'].mean() * 100
        
        print(f"\nQuery Performance:")
        print(f"  Frequent values (top 10):")
        print(f"    Avg base access: {avg_freq_access:.3f}%")
        print(f"    All correct: {df_freq['correct'].all()}")
        print(f"  Rare values (bottom 10):")
        print(f"    Avg base access: {avg_rare_access:.3f}%")
        print(f"    All correct: {df_rare['correct'].all()}")
        
        results.append({
            'skew_name': skew_name,
            'alpha': alpha,
            'unique_codes': stats['num_unique_codes'],
            'avg_freq_base_access_pct': avg_freq_access,
            'avg_rare_base_access_pct': avg_rare_access,
            'all_correct': df_freq['correct'].all() and df_rare['correct'].all()
        })
    
    # Create summary
    df = pd.DataFrame(results)
    
    output_dir = Path('results/benchmarks')
    output_path = output_dir / 'stretch_goal_skewed_data.csv'
    df.to_csv(output_path, index=False)
    
    print("SUMMARY: ROBUSTNESS TO SKEW")
    print(df.to_string(index=False))
    
    # Key findings
    print("KEY FINDINGS")
    
    # Correctness
    if df['all_correct'].all():
        print("Correctness maintained across all skew levels (zero false negatives)")
    
    # Frequent value handling
    max_freq_access = df['avg_freq_base_access_pct'].max()
    min_freq_access = df['avg_freq_base_access_pct'].min()
    
    print(f"\nFrequent values:")
    print(f"  Base access range: {min_freq_access:.3f}% - {max_freq_access:.3f}%")
    if max_freq_access < 0.1:
        print(f" Excellent: Frequent values get unique codes (near 0% access)")
    
    # Rare value handling
    max_rare_access = df['avg_rare_base_access_pct'].max()
    print(f"\nRare values:")
    print(f"  Base access range: {df['avg_rare_base_access_pct'].min():.3f}% - {max_rare_access:.3f}%")
    if max_rare_access < 1.0:
        print(f"  Good: Rare values handled efficiently (<1% access)")
    
    # Unique codes vs skew
    print(f"\nUnique codes allocated:")
    for _, row in df.iterrows():
        print(f"  {row['skew_name']}: {row['unique_codes']} codes")
    
    print(f"\nConclusion: Sketches automatically adapt to skew by allocating")
    print(f"  unique codes to frequent values, maintaining robust performance")
    
    print(f"\nResults saved to: {output_path}")


def visualize_skew_impact():
    """Create visualization of skew impact (optional)"""
    
    print("GENERATING VISUALIZATION")    
    # Load results
    df = pd.read_csv('results/benchmarks/stretch_goal_skewed_data.csv')
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot Unique codes vs skew
    ax1.plot(df['alpha'], df['unique_codes'], marker='o', linewidth=2, markersize=8)
    ax1.set_xlabel('Skew Parameter (α)', fontsize=12)
    ax1.set_ylabel('Unique Codes Allocated', fontsize=12)
    ax1.set_title('Sketch Adaptation to Skew', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Plot Base access vs skew
    ax2.plot(df['alpha'], df['avg_freq_base_access_pct'], 
             marker='o', label='Frequent Values', linewidth=2, markersize=8)
    ax2.plot(df['alpha'], df['avg_rare_base_access_pct'], 
             marker='s', label='Rare Values', linewidth=2, markersize=8)
    ax2.set_xlabel('Skew Parameter (α)', fontsize=12)
    ax2.set_ylabel('Base Access Rate (%)', fontsize=12)
    ax2.set_title('Performance Under Skew', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path('results/plots/skewed_data_analysis.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    print(f"Visualization saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    test_skewed_data()
    
    try:
        visualize_skew_impact()
    except Exception as e:
        print(f"\nVisualization skipped: {e}")