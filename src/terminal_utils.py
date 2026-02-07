import numpy as np
import pandas as pd

def plot_ascii_chart(series_list, labels=None, height=20, width=80):
    if not series_list:
        return

    # Convert all to numpy arrays
    data = [np.array(s) for s in series_list]
    n_points = len(data[0])
    
    # Validation
    if any(len(s) != n_points for s in data):
        print("Error: All series must have the same length.")
        return

    # Sampling
    step = max(1, n_points // width)
    indices = np.arange(0, n_points, step)
    
    sampled_data = [s[indices] for s in data]
    
    # Determine global min/max for scaling
    all_values = np.concatenate(sampled_data)
    min_val = np.min(all_values)
    max_val = np.max(all_values)
    
    if min_val == max_val:
        min_val -= 1
        max_val += 1
        
    range_val = max_val - min_val
    
    symbols = ['@', '.', 'x', '+']
    
    # Create canvas
    print("-" * (len(sampled_data[0]) + 10))
    if labels:
        legend = " | ".join([f"{labels[i]} ({symbols[i%len(symbols)]})" for i in range(len(labels))])
        print(f"Legend: {legend}")
    print("-" * (len(sampled_data[0]) + 10))

    rows = []
    
    for h in range(height):
        current_line_str = ""
        
        if h == 0:
            current_line_str += f"{max_val:8.2f} |"
        elif h == height - 1:
            current_line_str += f"{min_val:8.2f} |"
        elif h == height // 2:
             mid_val = (max_val + min_val) / 2
             current_line_str += f"{mid_val:8.2f} |"
        else:
            current_line_str += f"{'':8} |"
            
        for i in range(len(sampled_data[0])):
            char_to_print = " "
            points_here = []
            
            for s_idx, s in enumerate(sampled_data):
                val = s[i]
                normalized = (val - min_val) / range_val 
                row_idx = int(round((1.0 - normalized) * (height - 1)))
                
                if row_idx == h:
                    points_here.append(s_idx)
            
            if len(points_here) > 1:
                char_to_print = "%" # Overlap
            elif len(points_here) == 1:
                char_to_print = symbols[points_here[0] % len(symbols)]
            
            current_line_str += char_to_print
            
        rows.append(current_line_str)
        
    for row in rows:
        print(row)
    print("-" * (len(sampled_data[0]) + 10))
