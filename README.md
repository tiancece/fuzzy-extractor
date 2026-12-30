# Fuzzy Extractor Parameter Optimization

Parameter optimization and visualization for Repetition+BCH-based fuzzy extractors.

## Features

- 📊 **3D Visualization**: Trade-off analysis of security, reliability, and compression ratio
- 🔢 **Multi-Parameter Search**: Automatic optimal parameter configuration search
- 💾 **Result Export**: Detailed parameter sets in CSV format

## Quick Start
### Installation

```bash
pip install numpy scipy pandas matplotlib galois
```

### Run Programs

```bash
# Generate Repetition + BCH parameters
python Rep_BCH_para.py
```

## Project Structure

```
fuzzy_extractor/
├── MinEntropyBound.py          # Min-entropy bound calculations
├── Rep_BCH_para.py             # Rep+BCH parameter search
└── Rep_BCH_parameters_UHF/     # Rep+BCH output results
```

### Core Modules

- **MinEntropyBound.py**: Three conditional min-entropy calculation methods
- **Rep_BCH_para.py**: Parameter optimization for Repetition+BCH codes

## Configuration

### Main Parameters

```python
output_length = 128        # Output key length (bits)
H_out = 0.98               # Output min-entropy density

# Input parameter grid
input_entropy_list = [0.76, 0.81, 0.87, 0.92, 0.98]  # Input entropy densities
fail_prob_log_list = [6, 9]                          # Failure probability (-log10)
ber_list = [0.05, 0.10, 0.15, 0.20, 0.25]            # Bit error rates
```

### Environment Variables

```bash
# Skip already computed combinations
export SKIP_EXISTING=1

# Only generate plots from existing CSV files
export PLOT_ONLY=1

# Show plot windows
export SHOW_PLOT=1
```

Windows PowerShell:

```powershell
$env:PLOT_ONLY="1"
python Rep_BCH_para.py
```

## Output Files

### CSV Files

Each parameter combination generates a CSV file containing all parameter configurations that satisfy the constraints:

- **File naming**: `{scheme}_para_ie{entropy}_fl{fail_prob}_ber{error_rate}.csv`
- **Content**: Encoding parameters, failure probability, output entropy, compression ratio, etc.

### Visualization

- **Single-combo plots**: 3D scatter plots showing parameter space and constraint planes
- **Multi-combo plots**: 50 subplot grid displaying all parameter combinations
