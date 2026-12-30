import numpy as np
import math
import sys
import galois
from math import floor
from scipy.stats import binom
from scipy.special import comb
from MinEntropyBound import entropy_bound, entropy_bound_iid, entropy_bound_iid_long
import pandas as pd
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  
import glob


def detection_error(d, p):
    """
    d: codeword_distance
    p: bit_error_probability
    Formula: 1 - sum_{i=0}^{floor((d-1)/2)} C(d,i) p^i (1-p)^(d-i)
    """
    if d <= 0:
        return 0.0
    upper = floor((d - 1) / 2)
    s = 0.0
    for i in range(0, upper + 1):
        s += comb(d, i) * (p ** i) * ((1 - p) ** (d - i))
    return 1.0 - s

def prob_error(n, k, p):
    """
    n: code_length
    k: message_length
    p: bit_error_probability
    Formula: (2**k-1) * 2^{-n} * sum_{d=0}^{n} C(n,d) * p_e(d)
    """
    total = 0.0
    z = 2 ** k
    for d in range(0, n + 1):
        total += comb(n, d) * detection_error(d, p)
    return (z - 1) * (2.0 ** (-n)) * total


def get_bch_table(n):
    """
    Generate BCH parameter matrix for specified code length n, shape (r, 3), each row [n, k, t]
    """
    results = []
    roots_found = set()  # Set to store all roots found so far
    t_design = 1  # Start with design distance t=1
    prev_k = None
    
    while True:
        # Calculate the target root for current design t
        # BCH codes use consecutive odd powers: alpha^1, alpha^3, alpha^5, ..., alpha^(2t-1)
        target_root = 2 * t_design - 1
        
        # Add the target root and its conjugates to the set
        if (target_root % n) not in roots_found:
            val = target_root % n
            cycle = set()  # Find the conjugacy class (cyclotomic coset)
            while val not in cycle:
                cycle.add(val)
                val = (val * 2) % n  # Binary field conjugates: alpha, alpha^2, alpha^4, ...
            roots_found.update(cycle)
        
        # Calculate message length k from number of parity bits
        num_parity_bits = len(roots_found)
        k = n - num_parity_bits
        
        # Stop when k becomes too small (k <= 1)
        if k <= 1:
            break
            
        # Calculate actual error correction capability t_actual
        # Method: Find the longest consecutive odd sequence in roots_found
        max_consecutive_odd = 0
        check_odd = 1
        while True:
            if (check_odd % n) in roots_found:
                max_consecutive_odd = check_odd
                check_odd += 2
            else:
                break
        
        # By BCH bound: minimum distance d >= first_missing_odd_index + 1
        # Therefore: t = floor((d-1)/2) = (first_missing_odd_index - 1) / 2
        first_missing_odd = 1
        while (first_missing_odd % n) in roots_found:
            first_missing_odd += 2
            
        t_actual = (first_missing_odd - 1) // 2
        
        # Record results: only when k changes (keep maximum t for each k)
        if not results or results[-1][1] != k:
            results.append([n, k, t_actual])
        else:
            # If k hasn't changed, update t to the larger value
            results[-1][2] = max(results[-1][2], t_actual)
            
        t_design += 1  # Increment design distance for next iteration
        
    # Convert results to numpy matrix with 3 columns [n, k, t]
    if results:
        return np.asarray(results, dtype=int)
    else:
        return np.empty((0, 3), dtype=int)
    

def plot_3d_scatter_with_bounds(rows, cond_entropy_bound, fail_prob_log, compression_limit, title, output_png):

    import numpy as np
    x = np.array([r['-log(fail)'] for r in rows], dtype=float)
    y = np.array([r['Output_Min_Entropy'] for r in rows], dtype=float)
    z = np.array([r['Compression_Ratio'] for r in rows], dtype=float)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[valid], y[valid], z[valid]

    fig = plt.figure(figsize=(16, 8), constrained_layout=True)
    try:
        fig.set_constrained_layout_pads(w_pad=1.0, h_pad=0.6, wspace=0.2, hspace=0.2)
    except Exception:
        pass
    ax = fig.add_subplot(111, projection='3d')

    has_points = x.size and y.size and z.size
    if has_points:
        sc = ax.scatter(x, y, z, c=z, cmap='viridis', s=48, depthshade=True)
        cb = fig.colorbar(sc, ax=ax, pad=0.005, fraction=0.022, shrink=0.92)
        cb.set_label('Compression Ratio', rotation=90)
        try:
            cb.ax.tick_params(pad=1)
            cb.ax.yaxis.set_label_position('right')
        except Exception:
            pass
    if has_points:
        try:
            idx_min = int(np.argmin(z))
            x_min_pt, y_min_pt, z_min_pt = float(x[idx_min]), float(y[idx_min]), float(z[idx_min])
            ax.scatter([x_min_pt], [y_min_pt], [z_min_pt],
                       s=160, marker='s', facecolors='none', edgecolors='magenta', linewidths=1.8,
                       depthshade=False)
        except Exception:
            pass

    if x.size:
        x_min, x_max = float(min(x.min(), fail_prob_log)), float(max(x.max(), fail_prob_log))
    else:
        x_min, x_max = fail_prob_log, fail_prob_log
    if y.size:
        y_min, y_max = float(min(y.min(), cond_entropy_bound)), float(max(y.max(), cond_entropy_bound))
    else:
        y_min, y_max = cond_entropy_bound, cond_entropy_bound
    if z.size:
        z_min, z_max = float(min(z.min(), compression_limit)), float(max(z.max(), compression_limit))
    else:
        z_min, z_max = compression_limit, compression_limit

    pad = 0.5
    if x_min == x_max:
        x_max = x_min + pad
    if y_min == y_max:
        y_max = y_min + pad
    if z_min == z_max:
        try:
            pad_z = max((compression_limit if np.isfinite(compression_limit) else 1.0) * 0.2, 1.0)
        except Exception:
            pad_z = 1.0
        z_min = max(0.0, z_max - pad_z)

    n_grid = 30
    Y1, Z1 = np.meshgrid(np.linspace(y_min, y_max, n_grid), np.linspace(z_min, z_max, n_grid))
    X1 = np.full_like(Y1, fill_value=fail_prob_log)
    ax.plot_surface(X1, Y1, Z1, alpha=0.15, color='red', edgecolor='none')

    X2, Z2 = np.meshgrid(np.linspace(x_min, x_max, n_grid), np.linspace(z_min, z_max, n_grid))
    Y2 = np.full_like(X2, fill_value=cond_entropy_bound)
    ax.plot_surface(X2, Y2, Z2, alpha=0.15, color='green', edgecolor='none')

    X3, Y3 = np.meshgrid(np.linspace(x_min, x_max, n_grid), np.linspace(y_min, y_max, n_grid))
    Z3 = np.full_like(X3, fill_value=compression_limit)
    ax.plot_surface(X3, Y3, Z3, alpha=0.25, color='cyan', edgecolor='none')

    ax.set_xlabel('-log(fail)', labelpad=10)
    ax.set_ylabel('Output Min-Entropy', labelpad=10)
    ax.set_zlabel('Compression Ratio', labelpad=1.0)
    ax.set_title(title)
    try:
        ax.zaxis.set_rotate_label(True)
        ax.zaxis.label.set_rotation(90)
        ax.zaxis.label.set_verticalalignment('center')
        ax.zaxis.label.set_horizontalalignment('center')
        try:
            ax.zaxis._axinfo['label']['space_factor'] = 0.85
        except Exception:
            pass
        try:
            ax.zaxis.set_label_coords(0.90, 0.5)
            ax.zaxis.set_label_coords(0.96, 0.5)
        except Exception:
            pass
    except Exception:
        pass

    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D
    legend_handles = []
    if has_points:
        legend_handles.append(
            Line2D([0], [0], marker='o', color='w',
                   label='Valid parameter sets (color = compression ratio)',
                   markerfacecolor='gray', markersize=6)
        )
        legend_handles.append(
            Line2D([0], [0], marker='s', color='magenta', label='Min compression point', markersize=8,
                   markerfacecolor='none')
        )
    legend_handles.extend([
        mpatches.Patch(color='red', alpha=0.15, label=f'Threshold: -log(fail) ≥ {fail_prob_log}'),
        mpatches.Patch(color='green', alpha=0.15, label=f'Threshold: min-entropy ≥ {cond_entropy_bound:.3f}'),
        mpatches.Patch(color='cyan', alpha=0.25, label=f'Threshold: compression ≤ {compression_limit}')
    ])
    
    ax.legend(
        handles=legend_handles,
        loc='upper left',
        bbox_to_anchor=(0.02, 0.98),
        bbox_transform=ax.transAxes,
        framealpha=0.85,
        borderaxespad=0.0,
    )

    try:
        from matplotlib.ticker import FormatStrFormatter, MaxNLocator
        ax.zaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        ax.zaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    except Exception:
        pass

    ax.view_init(elev=22, azim=35)
    try:
        extra_artists = [ax.zaxis.label]
        plt.savefig(output_png, dpi=300, bbox_inches='tight', bbox_extra_artists=extra_artists)
        try:
            output_pdf = os.path.splitext(output_png)[0] + '.pdf'
            plt.savefig(output_pdf, format='pdf', bbox_inches='tight', bbox_extra_artists=extra_artists)
            print(f"3D plot saved (PNG+PDF): {output_png}, {output_pdf}")
        except Exception as e_pdf:
            print(f"Failed to save PDF plot: {e_pdf}")
        if 'output_pdf' not in locals():
            print(f"3D plot saved: {output_png}")
    except Exception as e:
        print(f"Failed to save figure: {e}")

    show_flag = True
    try:
        show_flag = bool(int(os.getenv('SHOW_PLOT', '0')))
    except Exception:
        show_flag = True
    if show_flag:
        try:
            plt.show(block=False)
            plt.pause(1)
            plt.close(fig)
        except Exception as e:
            print(f"Failed to show figure: {e}")
    plt.close(fig)


def plot_multi_combo_3d(combos_data, output_png):
    """
    Comprehensive figure: multiple 3D subplots, unified discrete color bar, high contrast color palette, extremely compact layout.
    """
    import numpy as np
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm
    if not combos_data:
        print("No combo data available. Skipping multi-plot.")
        return

    all_z = []
    for combo in combos_data:
        rows = combo.get('rows', [])
        all_z.extend([r['Compression_Ratio'] for r in rows if np.isfinite(r['Compression_Ratio'])])
    if not all_z:
        comp_limits = [c.get('comp_limit') for c in combos_data if np.isfinite(c.get('comp_limit', np.inf))]
        if comp_limits:
            z_min = 0.0
            z_max = float(max(comp_limits))
        else:
            z_min, z_max = 0.0, 1.0
    else:
        z_min = float(min(all_z))
        z_max = float(max(all_z))

    bins = 8
    if z_min == z_max:
        z_min -= 0.5
        z_max += 0.5
    boundaries = np.linspace(z_min, z_max, bins + 1)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([
        '#e41a1c',  # red
        '#377eb8',  # blue
        '#4daf4a',  # green
        '#984ea3',  # purple
        '#ff7f00',  # orange
        '#ffff33',  # yellow
        '#a65628',  # brown
        '#f781bf',  # pink
    ])
    norm = mcolors.BoundaryNorm(boundaries, ncolors=cmap.N, clip=True)

    n = len(combos_data)
    cols = 6
    rows_grid = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(cols * 20.0, rows_grid * 14.0), constrained_layout=False)

    for idx, combo in enumerate(combos_data, start=1):
        ax = fig.add_subplot(rows_grid, cols, idx, projection='3d')
        rows = combo.get('rows', [])
        cond_entropy_bound = combo.get('cond_entropy_bound', 0.0)
        fail_prob_log = combo.get('fail_prob_log', 0.0)
        compression_limit = combo.get('comp_limit', float('inf'))
        title = combo.get('title', '')

        x = np.array([r['-log(fail)'] for r in rows], dtype=float)
        y = np.array([r['Output_Min_Entropy'] for r in rows], dtype=float)
        z = np.array([r['Compression_Ratio'] for r in rows], dtype=float)
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        x, y, z = x[valid], y[valid], z[valid]

        if x.size:
            sc = ax.scatter(x, y, z, c=z, cmap=cmap, norm=norm, s=220, depthshade=False)

        x_min, x_max = (float(min(x.min(), fail_prob_log)) if x.size else fail_prob_log,
                        float(max(x.max(), fail_prob_log)) if x.size else fail_prob_log)
        y_min, y_max = (float(min(y.min(), cond_entropy_bound)) if y.size else cond_entropy_bound,
                        float(max(y.max(), cond_entropy_bound)) if y.size else cond_entropy_bound)
        z_min_ax, z_max_ax = (float(min(z.min(), compression_limit)) if z.size else compression_limit,
                              float(max(z.max(), compression_limit)) if z.size else compression_limit)

        pad = 0.5
        if x_min == x_max:
            x_max = x_min + pad
        if y_min == y_max:
            y_max = y_min + pad
        if z_min_ax == z_max_ax:
            try:
                pad_z = max((compression_limit if np.isfinite(compression_limit) else 1.0) * 0.2, 1.0)
            except Exception:
                pad_z = 1.0
            z_min_ax = max(0.0, z_max_ax - pad_z)

        n_grid = 20
        Y1, Z1 = np.meshgrid(np.linspace(y_min, y_max, n_grid), np.linspace(z_min_ax, z_max_ax, n_grid))
        X1 = np.full_like(Y1, fill_value=fail_prob_log)
        ax.plot_surface(X1, Y1, Z1, alpha=0.12, color='red', edgecolor='none')

        X2, Z2 = np.meshgrid(np.linspace(x_min, x_max, n_grid), np.linspace(z_min_ax, z_max_ax, n_grid))
        Y2 = np.full_like(X2, fill_value=cond_entropy_bound)
        ax.plot_surface(X2, Y2, Z2, alpha=0.12, color='green', edgecolor='none')

        X3, Y3 = np.meshgrid(np.linspace(x_min, x_max, n_grid), np.linspace(y_min, y_max, n_grid))
        Z3 = np.full_like(X3, fill_value=compression_limit if np.isfinite(compression_limit) else (z_max_ax if z.size else z_max))
        ax.plot_surface(X3, Y3, Z3, alpha=0.18, color='cyan', edgecolor='none')

        ax.set_xlabel('-log(fail)', labelpad=20, fontsize=32, fontweight='bold')
        ax.set_ylabel('Output Min-Entropy', labelpad=20, fontsize=32, fontweight='bold')
        ax.set_zlabel('Compression Ratio', labelpad=16, fontsize=32, fontweight='bold')
        ax.set_title(title, fontsize=36, fontweight='bold', y=0.92)
        try:
            ax.tick_params(axis='x', labelsize=28, width=1.0, pad=1)
            ax.tick_params(axis='y', labelsize=28, width=1.0, pad=1)
            ax.tick_params(axis='z', labelsize=28, width=1.0, pad=1)
            for t in ax.get_xticklabels():
                t.set_fontweight('bold')
            for t in ax.get_yticklabels():
                t.set_fontweight('bold')
            for t in ax.get_zticklabels():
                t.set_fontweight('bold')
        except Exception:
            pass
        try:
            ax.zaxis.set_rotate_label(True)
            ax.zaxis.label.set_rotation(90)
            ax.zaxis.label.set_verticalalignment('center')
            ax.zaxis.label.set_horizontalalignment('center')
            ax.zaxis._axinfo['label']['space_factor'] = 0.7
        except Exception:
            pass
        try:
            from matplotlib.ticker import FormatStrFormatter, MaxNLocator
            ax.zaxis.set_major_formatter(FormatStrFormatter('%.0f'))
            ax.zaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        except Exception:
            pass

        ax.view_init(elev=22, azim=35)

    title_artist = None
    try:
        title_artist = fig.suptitle(
            'Rep+BCH Results across parameter combinations',
            fontsize=64,
            fontweight='bold',
            y=0.89,
            x=0.65,
        )
    except Exception:
        title_artist = None
    try:
        fig.subplots_adjust(left=0.005, right=0.985, wspace=-0.72, hspace=0.06)
        fig.subplots_adjust(left=0.005, right=0.985, wspace=-0.72, hspace=0.06)
    except Exception:
        pass

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    tick_centers = (boundaries[:-1] + boundaries[1:]) / 2
    cbar = fig.colorbar(
        sm,
        ax=fig.axes,
        pad=0.01,
        fraction=0.028,
        shrink=0.9,
        boundaries=boundaries,
        ticks=tick_centers,
        spacing='proportional',
        drawedges=True,
    )
    cbar.set_label('Compression Ratio', fontsize=60, fontweight='bold')
    try:
        from matplotlib.ticker import FormatStrFormatter
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        cbar.update_ticks()
    except Exception:
        pass
    cbar.ax.tick_params(labelsize=50)
    try:
        for t in cbar.ax.get_yticklabels():
            t.set_fontweight('bold')
    except Exception:
        pass

    try:
        extra_artists = [ax.zaxis.label for ax in fig.axes if hasattr(ax, 'zaxis')]
        if title_artist is not None:
            extra_artists.append(title_artist)
        output_pdf = os.path.splitext(output_png)[0] + '.pdf'
        plt.savefig(output_pdf, format='pdf', bbox_inches='tight', bbox_extra_artists=extra_artists)
        print(f"Saved multi 3D plot (PDF): {output_pdf}")
    except Exception as e:
        print(f"Failed to save multi figure: {e}")

    show_flag = True
    try:
        show_flag = bool(int(os.getenv('SHOW_PLOT', '1')))
    except Exception:
        show_flag = True
    if show_flag:
        try:
            plt.show()
        except Exception as e:
            print(f"Failed to show multi figure: {e}")
    plt.close(fig)
    

# ---------------------------------------------------------
# Main Execution Blocks
# ---------------------------------------------------------
UHF = True
AUHF = False
SB_SHIFT = False
SB_ECC = False

if __name__ == "__main__":
    # Control flag: allows disabling this section via environment variable
    run_s1 = bool(int(os.getenv('RUN_SECTION_1', '1')))

    if run_s1:
        print("=== Section: Rep+BCH ===")
        
        # Determine threshold mode and set mode-specific output directory
        threshold_mode = ('AUHF' if AUHF else 'SB_SHIFT' if SB_SHIFT else 'SB_ECC' if SB_ECC else 'UHF')
        out_dir = f"Rep_BCH_parameters_{threshold_mode}"
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            print(f"Failed to create output directory '{out_dir}': {e}")

        # Global constants
        binwidth = 0.001
        BCH_order_min = 5
        BCH_order_max = 14
        rep_order_min = 3
        rep_order_max = 11
        output_length = 128
        H_out = 0.98
        sd = 2**(-output_length*H_out) - 2**(-output_length)
        if UHF:
            cond_entropy_bound = -2 * np.log2(sd) + output_length - 2
        if AUHF:
            AUHF_order = 388 # The minimum value of AUHF_order to make the cond_entropy_bound meaningful
            entropy_loss = -1 * np.log2(4 * (sd ** 2) - 2 ** (output_length-AUHF_order) * (math.ceil(2**(BCH_order_max)/AUHF_order) - 1))
            cond_entropy_bound = entropy_loss + output_length
        if SB_SHIFT:
            cond_entropy_bound = -2 * np.log2(sd) + output_length - 1
        if SB_ECC:
            cond_entropy_bound = -2 * np.log2(sd) + output_length + output_length - 1

        # Parameter grids 
        input_entropy_list = [0.76, 0.81, 0.87, 0.92 ,0.98]
        fail_prob_log_list = [6, 9]
        ber_list = [0.05, 0.10, 0.15, 0.20, 0.25]

        # Compression upper bounds per (H_in, log_fail, BER) combo.
        COMP_LIMITS = {
            '0.76-6-0.05': 25.0,  
            '0.76-6-0.10': 43.0,
            '0.76-6-0.15': 105.0,
            '0.76-6-0.20': 225.0,
            '0.76-6-0.25': 1075.0,
            '0.76-9-0.05': 28.0,
            '0.76-9-0.10': 50.0,
            '0.76-9-0.15': 115.0,
            '0.76-9-0.20': 263.0,
            '0.76-9-0.25': 1120.0,
            '0.81-6-0.05': 21.0,
            '0.81-6-0.10': 36.0,
            '0.81-6-0.15': 70.0,
            '0.81-6-0.20': 160.0,
            '0.81-6-0.25': 350.0,
            '0.81-9-0.05': 22.0,
            '0.81-9-0.10': 41.0,
            '0.81-9-0.15': 78.0,
            '0.81-9-0.20': 175.0,
            '0.81-9-0.25': 485.0,
            '0.87-6-0.05': 18.0,
            '0.87-6-0.10': 31.0,
            '0.87-6-0.15': 54.0,
            '0.87-6-0.20': 100.0,
            '0.87-6-0.25': 223.0,
            '0.87-9-0.05': 20.0,
            '0.87-9-0.10': 35.0,
            '0.87-9-0.15': 60.0,
            '0.87-9-0.20': 110.0,
            '0.87-9-0.25': 250.0,
            '0.92-6-0.05': 16.0,
            '0.92-6-0.10': 24.0,
            '0.92-6-0.15': 46.0,
            '0.92-6-0.20': 70.0,
            '0.92-6-0.25': 136.0,
            '0.92-9-0.05': 18.0,
            '0.92-9-0.10': 30.0,
            '0.92-9-0.15': 48.0,
            '0.92-9-0.20': 82.0,
            '0.92-9-0.25': 150.0,
            '0.98-6-0.05': 14.0,
            '0.98-6-0.10': 21.0,
            '0.98-6-0.15': 36.0,
            '0.98-6-0.20': 55.0,
            '0.98-6-0.25': 100.0,
            '0.98-9-0.05': 16.0,
            '0.98-9-0.10': 25.0,
            '0.98-9-0.15': 40.0,
            '0.98-9-0.20': 60.0,
            '0.98-9-0.25': 120.0,
        }
        def comp_key(h_in, log_fail, ber):
            # Normalize to match keys
            try:
                return f"{float(h_in):.2f}-{int(log_fail)}-{float(ber):.2f}"
            except Exception:
                return f"{h_in}-{log_fail}-{ber}"

        # If only plotting from saved CSVs, skip computation loop and load from disk
        PLOT_ONLY = bool(int(os.getenv('PLOT_ONLY', '0')))
        if PLOT_ONLY:
            print("PLOT_ONLY is set: loading rows from saved CSV files...")
            pattern = os.path.join(out_dir, 'Rep_BCH_para_ie*_fl*_ber*.csv')
            csv_files = sorted(glob.glob(pattern))
            all_combos = []
            for csv_path in csv_files:
                base = os.path.basename(csv_path)
                try:
                    parts = base.replace('Rep_BCH_para_ie', '').replace('.csv', '')
                    ie_part, rest = parts.split('_fl')
                    fl_part, ber_part = rest.split('_ber')
                    input_entropy = float(ie_part.replace('_', '.'))
                    fail_prob_log = float(fl_part)
                    BER = float(ber_part.replace('_', '.'))
                except Exception:
                    print(f"Skip unparsable file name: {base}")
                    continue

                try:
                    df_rows = pd.read_csv(csv_path)
                except Exception as e:
                    print(f"Failed to read {csv_path}: {e}")
                    continue
                rows = df_rows.to_dict(orient='records')

                comp_limit = COMP_LIMITS.get(comp_key(input_entropy, fail_prob_log, BER), float('inf'))

                plot_png = os.path.join(out_dir, f"Rep_BCH_para_plot_ie{str(input_entropy).replace('.', '_')}_fl{int(fail_prob_log)}_ber{str(BER).replace('.', '_')}.png")
                plot_3d_scatter_with_bounds(
                    rows,
                    cond_entropy_bound=cond_entropy_bound,
                    fail_prob_log=fail_prob_log,
                    compression_limit=(comp_limit if comp_limit != float('inf') else max([r['Compression_Ratio'] for r in rows], default=0.0)),
                    title=f"H_in={input_entropy}, log_fail={fail_prob_log}, BER={BER}",
                    output_png=plot_png
                )

                all_combos.append({
                    'rows': rows,
                    'cond_entropy_bound': cond_entropy_bound,
                    'fail_prob_log': fail_prob_log,
                    'comp_limit': (comp_limit if comp_limit != float('inf') else max([r['Compression_Ratio'] for r in rows], default=0.0)),
                    'title': f"H_in={input_entropy}, log_fail={fail_prob_log}, BER={BER}"
                })

            plot_multi_combo_3d(all_combos, output_png=os.path.join(out_dir, 'Rep_BCH_para_multi_plot.png'))
            sys.exit(0)

        # Iterate all combinations and produce one CSV+PNG per combo
        start_ie_str = os.getenv('0.76')
        start_lf_str = os.getenv('6')
        start_ber_str = os.getenv('0.10')
        has_start = bool(start_ie_str and start_lf_str and start_ber_str)
        if has_start:
            try:
                start_ie = float(start_ie_str)
                start_lf = float(start_lf_str)
                start_ber = float(start_ber_str)
            except Exception:
                has_start = False
                print("Invalid START_IE/START_LOG_FAIL/START_BER; ignoring start combo.")
        reached_start = (not has_start)

        skip_existing = bool(int(os.getenv('SKIP_EXISTING', '1')))
        include_saved_in_multi = bool(int(os.getenv('INCLUDE_SAVED_IN_MULTI', '1')))

        all_combos = []
        for input_entropy in input_entropy_list:
            for fail_prob_log in fail_prob_log_list:
                for BER in ber_list:
                    print(f"-- Combo: H_in={input_entropy}, log_fail={fail_prob_log}, BER={BER}")
                    bias = 2 ** (-input_entropy)
                    comp_limit = COMP_LIMITS.get(comp_key(input_entropy, fail_prob_log, BER), float('inf'))

                    # Handle start combo skipping
                    if not reached_start:
                        if has_start and (input_entropy == start_ie and fail_prob_log == start_lf and BER == start_ber):
                            reached_start = True
                        else:
                            print("Skipping (before START_* combo)")
                            continue

                    # Early skip: if CSV already exists and skipping is enabled, skip heavy computation
                    ie_str = str(input_entropy).replace('.', '_')
                    fpl_str = str(fail_prob_log)
                    ber_str = str(BER).replace('.', '_')
                    filename_csv = os.path.join(out_dir, f"Rep_BCH_para_ie{ie_str}_fl{fpl_str}_ber{ber_str}.csv")
                    plot_png = os.path.join(out_dir, f"Rep_BCH_para_plot_ie{ie_str}_fl{fpl_str}_ber{ber_str}.png")

                    if skip_existing and os.path.exists(filename_csv):
                        # If this is the explicitly requested START_* combo, do not skip
                        if not (has_start and (input_entropy == start_ie and fail_prob_log == start_lf and BER == start_ber)):
                            print(f"Skipping existing combo (CSV found): {os.path.basename(filename_csv)}")
                            try:
                                df_existing = pd.read_csv(filename_csv)
                                rows_existing = df_existing.to_dict(orient='records')
                                all_combos.append({
                                    'rows': rows_existing,
                                    'cond_entropy_bound': cond_entropy_bound,
                                    'fail_prob_log': fail_prob_log,
                                    'comp_limit': (comp_limit if comp_limit != float('inf') else max([r['Compression_Ratio'] for r in rows_existing], default=0.0)),
                                    'title': f"H_in={input_entropy}, log_fail={fail_prob_log}, BER={BER}"
                                })
                            except Exception as e:
                                print(f"Failed to preload existing CSV for multi-plot: {e}")
                            continue

                    rows_temp = []
                    print(bias, comp_limit)

                    # Iterate over repetition code lengths
                    for rep in range(rep_order_min, rep_order_max + 1, 2): 
                        print("Current repetition code length: ", rep)
                        pe = binom.sf((rep - 1) / 2, rep, BER)

                        # Iterate over BCH code orders
                        for m in range(BCH_order_min, BCH_order_max + 1): 
                            N_orig = 2**m - 1  # Original BCH code length
                            Array_Base = get_bch_table(N_orig)  # Get all possible BCH parameters for this length
                            num_rows = Array_Base.shape[0]
                            print("Current BCH code length upper limit: ", N_orig)

                            # Iterate over all BCH parameter combinations for this code length
                            for i in range(num_rows):
                                row = Array_Base[i].copy()
                                original_k = int(row[1])  # Message length
                                original_n = int(row[0])  # Code length
                                original_t = int(row[2])  # Error correction capability
                                print("Current standard BCH encoding parameters: ", original_n, original_k, original_t)

                                # Calculate shortening limit to maintain reasonable code rate
                                limit = min(2**(m-1) - 2, original_k - 1)

                                # Iterate over shortening amounts (delta)
                                for delta in range(0, int(limit) + 1):
                                    N_curr = original_n - delta  # Shortened code length
                                    K_curr = original_k - delta  # Shortened message length
                                    
                                    # Special constraint for SB_ECC mode: require exact output length
                                    if SB_ECC:
                                        if K_curr != output_length:
                                            continue

                                    # Compression check first
                                    ratio_curr = (N_curr * rep) / output_length
                                    if ratio_curr >= comp_limit:
                                        continue

                                    sf = binom.sf(original_t, N_curr, pe)
                                    log_val = float('inf') if sf == 0 else -np.log10(sf)

                                    if (log_val < fail_prob_log) or (K_curr < cond_entropy_bound):
                                        continue

                                    # Calculate conditional min-entropy using appropriate method based on size
                                    total_bits = N_curr * rep
                                    if (total_bits - K_curr > 1000) or (total_bits > 1250): # This is the upper bound that we can exactly calculate in reasonable time
                                        # Use IID approximation for large parameters
                                        if (total_bits - K_curr < 1000) and (total_bits < 2000): # This is the upper limit of values we can accurately represent within the double-precision floating-point range.
                                            cond_entropy = entropy_bound_iid(total_bits, K_curr, bias)
                                        else: 
                                            cond_entropy = entropy_bound_iid_long(total_bits, K_curr, bias)
                                    else:
                                        # Use exact calculation for smaller parameters
                                        ps_arr = bias * np.ones(total_bits)
                                        cond_entropy = entropy_bound(total_bits, K_curr, ps_arr, binwidth)

                                    # Stop if entropy bound is not satisfied
                                    if cond_entropy <= cond_entropy_bound:
                                        break

                                    # Print current valid parameter set
                                    print("Current Rep code: ", rep, 1, int((rep-1)/2))
                                    print("Current BCH code: ", N_curr, K_curr, original_t)
                                    print("Current -log(fail): ", log_val)
                                    print("Current remaining conditional min-entropy: ", cond_entropy)
                                    print("Current compression ratio: ", ratio_curr) 

                                    # Append valid parameter set to results
                                    rows_temp.append({
                                        'Rep_n': rep,
                                        'Rep_k': 1,
                                        'Rep_t': int((rep-1)/2),
                                        'BCH_n': N_curr,
                                        'BCH_k': K_curr,
                                        'BCH_t': original_t,
                                        '-log(fail)': float(f"{log_val:.6f}"),
                                        'Output_Min_Entropy': float(f"{cond_entropy:.6f}"),
                                        'Compression_Ratio': float(f"{ratio_curr:.6f}")
                                    })

                    rows = rows_temp

                    # filename_csv and plot_png already computed above
                    df = pd.DataFrame(rows, columns=['Rep_n','Rep_k','Rep_t','BCH_n','BCH_k','BCH_t','-log(fail)','Output_Min_Entropy','Compression_Ratio'])
                    df.to_csv(filename_csv, index=False, encoding='utf-8-sig')
                    print(f"Written: {filename_csv} ({len(rows)} rows)")

                    plot_3d_scatter_with_bounds(
                        rows,
                        cond_entropy_bound=cond_entropy_bound,
                        fail_prob_log=fail_prob_log,
                        compression_limit=(comp_limit if comp_limit != float('inf') else max([r['Compression_Ratio'] for r in rows], default=0.0)),
                        title=f"H_in={input_entropy}, log_fail={fail_prob_log}, BER={BER}",
                        output_png=plot_png
                    )

                    all_combos.append({
                        'rows': rows,
                        'cond_entropy_bound': cond_entropy_bound,
                        'fail_prob_log': fail_prob_log,
                        'comp_limit': (comp_limit if comp_limit != float('inf') else max([r['Compression_Ratio'] for r in rows], default=0.0)),
                        'title': f"H_in={input_entropy}, log_fail={fail_prob_log}, BER={BER}"
                    })

        # Draw consolidated multi-plot with all combos
        if include_saved_in_multi:
            pattern = os.path.join(out_dir, 'Rep_BCH_para_ie*_fl*_ber*.csv')
            csv_files = sorted(glob.glob(pattern))
            all_combos_loaded = []
            for csv_path in csv_files:
                base = os.path.basename(csv_path)
                try:
                    parts = base.replace('Rep_BCH_para_ie', '').replace('.csv', '')
                    ie_part, rest = parts.split('_fl')
                    fl_part, ber_part = rest.split('_ber')
                    ie_val = float(ie_part.replace('_', '.'))
                    lf_val = float(fl_part)
                    ber_val = float(ber_part.replace('_', '.'))
                except Exception:
                    print(f"Skip unparsable file name: {base}")
                    continue
                try:
                    df_rows = pd.read_csv(csv_path)
                except Exception as e:
                    print(f"Failed to read {csv_path}: {e}")
                    continue
                rows_loaded = df_rows.to_dict(orient='records')
                comp_limit_loaded = COMP_LIMITS.get(comp_key(ie_val, lf_val, ber_val), float('inf'))
                all_combos_loaded.append({
                    'rows': rows_loaded,
                    'cond_entropy_bound': cond_entropy_bound,
                    'fail_prob_log': lf_val,
                    'comp_limit': (comp_limit_loaded if comp_limit_loaded != float('inf') else max([r['Compression_Ratio'] for r in rows_loaded], default=0.0)),
                    'title': f"H_in={ie_val}, log_fail={lf_val}, BER={ber_val}"
                })
            plot_multi_combo_3d(all_combos_loaded, output_png=os.path.join(out_dir, 'Rep_BCH_para_multi_plot.png'))
        else:
            plot_multi_combo_3d(all_combos, output_png=os.path.join(out_dir, 'Rep_BCH_para_multi_plot.png'))



