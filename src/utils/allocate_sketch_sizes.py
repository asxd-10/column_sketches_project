def allocate_sketch_sizes(hotness_scores, memory_budget_mb, num_rows):
    """
    Greedy allocation: hottest columns get biggest sketches.
    
    Args:
        hotness_scores: {col_name: queries_per_100}
        memory_budget_mb: Total memory allowed
        num_rows: Number of rows
    
    Returns:
        {col_name: num_codes}
    """
    # Sort columns by hotness descending
    sorted_cols = sorted(hotness_scores.items(), key=lambda x: -x[1])
    
    allocations = {}
    used_memory = 0
    
    for col_name, score in sorted_cols:
        # Try to allocate largest sketch that fits budget
        for num_codes in [512, 256, 128]:
            bytes_per_row = 2 if num_codes > 256 else 1
            col_memory = num_rows * bytes_per_row / 1e6 
            
            if used_memory + col_memory <= memory_budget_mb:
                allocations[col_name] = num_codes
                used_memory += col_memory
                break
        else:
            # Can't fit even 128 codes - skip column
            allocations[col_name] = 128  # Minimal
    
    return allocations