class WorkloadTracker:
    def __init__(self, alpha=0.1):
        self.query_counts = {}  # col_name to Exponential Weighted Moving Average of queries/window
        self.alpha = alpha  # Smoothing factor
        self.window_size = 100  # Update every 100 queries
        self.current_window = {}
    
    def record_query(self, column):
        """Record that column was queried."""
        self.current_window[column] = self.current_window.get(column, 0) + 1
        
        # Update Exponential Weighted Moving Average every 100 queries
        if sum(self.current_window.values()) >= self.window_size:
            self._update_ewma()
    
    def _update_ewma(self):
        """Update exponentially-weighted moving average."""
        for col, count in self.current_window.items():
            old = self.query_counts.get(col, 0)
            self.query_counts[col] = self.alpha * count + (1 - self.alpha) * old
        
        self.current_window = {}
    
    def get_hotness_scores(self):
        """Return dict: col_name -> hotness score."""
        return self.query_counts.copy()