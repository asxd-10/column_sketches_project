"""
Generate plots for Deliverable 1 report.
"""

import sys
sys.path.append('.')

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11


def plot_base_access_rates(df: pd.DataFrame, output_dir: Path):
    """Plot base access rates by column and query type"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, col in enumerate(df['column'].unique()):
        ax = axes[idx]
        subset = df[df['column'] == col]
        
        # Box plot by query type
        data_to_plot = [
            subset[subset['query_type'] == 'equals']['base_access_rate'] * 100,
            subset[subset['query_type'] == 'less_than']['base_access_rate'] * 100,
            subset[subset['query_type'] == 'between']['base_access_rate'] * 100,
        ]
        
        ax.boxplot(data_to_plot, labels=['Equals', 'Less Than', 'Between'])
        ax.set_ylabel('Base Access Rate (%)')
        ax.set_title(f'{col}')
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='0.5% target')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'base_access_rates.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: base_access_rates.png")
    plt.close()


def plot_speedup_vs_selectivity(df: pd.DataFrame, output_dir: Path):
    """Plot speedup as function of selectivity"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for col in df['column'].unique():
        subset = df[df['column'] == col]
        
        # Scatter plot with trend
        ax.scatter(subset['selectivity'] * 100, subset['speedup'], 
                  label=col, alpha=0.6, s=30)
    
    ax.set_xlabel('Selectivity (%)')
    ax.set_ylabel('Speedup vs Full Scan')
    ax.set_title('Query Speedup vs Selectivity')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1, color='k', linestyle='-', alpha=0.3, linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'speedup_vs_selectivity.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: speedup_vs_selectivity.png")
    plt.close()


def plot_query_time_comparison(df: pd.DataFrame, output_dir: Path):
    """Compare sketch vs scan times"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, col in enumerate(df['column'].unique()):
        ax = axes[idx]
        subset = df[df['column'] == col]
        
        # Average times by query type
        avg_times = subset.groupby('query_type')[['sketch_time_ms', 'scan_time_ms']].mean()
        
        x = range(len(avg_times))
        width = 0.35
        
        ax.bar([i - width/2 for i in x], avg_times['sketch_time_ms'], 
               width, label='Sketch', color='steelblue')
        ax.bar([i + width/2 for i in x], avg_times['scan_time_ms'], 
               width, label='Full Scan', color='coral')
        
        ax.set_ylabel('Time (ms)')
        ax.set_title(f'{col}')
        ax.set_xticks(x)
        ax.set_xticklabels(avg_times.index, rotation=15)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'query_time_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: query_time_comparison.png")
    plt.close()


def print_summary_table(df: pd.DataFrame):
    """Print summary statistics table"""
    print("\n" + "="*70)
    print("DELIVERABLE 1: SUMMARY STATISTICS")
    print("="*70)
    
    for col in df['column'].unique():
        subset = df[df['column'] == col]
        
        print(f"\n{col}:")
        print(f"  Queries: {len(subset)}")
        print(f"  All correct: {subset['correct'].all()}")
        print(f"\n  Base Access Rate:")
        print(f"    Mean: {subset['base_access_rate'].mean()*100:.3f}%")
        print(f"    Median: {subset['base_access_rate'].median()*100:.3f}%")
        print(f"    Max: {subset['base_access_rate'].max()*100:.3f}%")
        print(f"\n  Speedup:")
        print(f"    Mean: {subset['speedup'].mean():.2f}x")
        print(f"    Median: {subset['speedup'].median():.2f}x")
        print(f"    Min: {subset['speedup'].min():.2f}x")
        print(f"    Max: {subset['speedup'].max():.2f}x")
        
        print(f"\n  By Query Type:")
        for qtype in ['equals', 'less_than', 'between']:
            qsubset = subset[subset['query_type'] == qtype]
            if len(qsubset) > 0:
                print(f"    {qtype}:")
                print(f"      Base access: {qsubset['base_access_rate'].mean()*100:.3f}%")
                print(f"      Speedup: {qsubset['speedup'].mean():.2f}x")


def main():
    """Generate all plots and summary"""
    
    # Load benchmark results
    results_path = Path('results/benchmarks/deliverable1_baseline.csv')
    
    if not results_path.exists():
        print(f"Error: {results_path} not found!")
        print("Run 'python scripts/benchmark_deliverable1.py' first")
        return
    
    df = pd.read_csv(results_path)
    
    # Create output directory
    output_dir = Path('results/plots')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating plots for Deliverable 1...")
    
    # Generate plots
    plot_base_access_rates(df, output_dir)
    plot_speedup_vs_selectivity(df, output_dir)
    plot_query_time_comparison(df, output_dir)
    
    # Print summary table
    print_summary_table(df)
    
    print(f"\n{'='*70}")
    print("Plot generation complete!")
    print(f"Plots saved to: {output_dir}")
    print("="*70)


if __name__ == "__main__":
    main()