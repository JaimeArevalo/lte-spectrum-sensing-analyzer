# Spectrum Sensing Analysis - LTE 5.9 GHz

## 📡 STRATEGIC CHANGE IMPLEMENTED

The change from **WiFi 2.4 GHz** to **LTE 5.9 GHz** analysis for the Channel Spectrum Sensing project has been successfully completed.

### ✅ **Why LTE?**

1. **Real Dataset**: The current dataset DOES contain real LTE signals
2. **Specific Information**: We have detailed LTE setup configuration
3. **Clear Structure**: LTE has well-defined channel structure (Resource Blocks)

## 🎯 **LTE DATASET CONFIGURATION**

- **Center frequency**: 5.9 GHz (downlink)
- **Bandwidth**: 10 MHz
- **Mode**: FDD (Frequency Division Duplex)
- **Traffic**: 5-50 Mbps variable
- **MCS**: Indices 1-28 (Modulation and Coding Scheme)
- **Platform**: srsRAN 21.04 with USRP X310
- **Setup**: eNB + UE in indoor testbed

## 🏗️ **IMPLEMENTED ARCHITECTURE**

### 1. **LTE Channel Analyzer** (`src/lte_analyzer.py`)

```python
class LTEChannelAnalyzer:
    """
    Specific analyzer for LTE channels based on Resource Blocks
    """
    def __init__(self):
        # LTE dataset configuration
        self.center_freq = 5.9e9  # 5.9 GHz
        self.bandwidth = 10e6     # 10 MHz
        self.num_rbs = 50         # 50 Resource Blocks
        self.rb_bandwidth = 180e3 # 180 kHz per RB
        
        # 5 analysis channels (10 RBs per channel)
        self.analysis_channels = {
            1: {'rbs': list(range(0, 10)), 'name': 'LTE Channel 1'},
            2: {'rbs': list(range(10, 20)), 'name': 'LTE Channel 2'},
            3: {'rbs': list(range(20, 30)), 'name': 'LTE Channel 3'},
            4: {'rbs': list(range(30, 40)), 'name': 'LTE Channel 4'},
            5: {'rbs': list(range(40, 50)), 'name': 'LTE Channel 5'}
        }
```

### 2. **LTE Dataset Loader** (`src/load_data.py`)

```python
class LTEDatasetLoader(DatasetLoader):
    """
    Specialized class for loading and filtering LTE signals from dataset
    """
    def _is_lte_signal(self, signal_info: Dict) -> bool:
        # Criteria to identify LTE:
        # 1. Effective bandwidth ~10 MHz
        # 2. Multiple spectral peaks (OFDMA structure)
        # 3. High spectral uniformity
        # 4. Absence of central carrier
        # 5. Reasonable total energy
```

### 3. **Main Integration** (`main.py`)

```python
# New arguments for LTE
parser.add_argument('--band', type=str, default='general',
                   choices=['general', 'lte', 'wifi_24ghz'],
                   help='Specific band to analyze')

parser.add_argument('--lte_band_only', action='store_true',
                   help='Filter only LTE 5.9 GHz signals')
```

## 🚀 **USAGE COMMANDS**

### **Basic LTE Analysis**
```bash
python main.py --band lte --channel_analysis
```

### **Analysis with Real Dataset**
```bash
python main.py --dataset data/dataset_unificado.hdf5 \
               --band lte --lte_band_only --channel_analysis
```

### **Quick Analysis (Testing)**
```bash
python main.py --band lte --max_samples 100 --epochs 5
```

### **Complete Analysis with Training**
```bash
python main.py --dataset data/dataset_unificado.hdf5 \
               --band lte --lte_band_only \
               --channel_analysis --epochs 50
```

### **Evaluation Only (No Training)**
```bash
python main.py --band lte --skip_training \
               --model_path results/models/best_model.pth
```

## 📊 **EXPECTED OUTPUT**

### **LTE Executive Report**
```
============================================================
SPECTRUM SENSING ANALYSIS - LTE 5.9 GHz
============================================================

EXECUTIVE SUMMARY:
  • Total LTE channels: 5
  • Occupied channels: 3
  • Free channels: 2
  • Occupancy rate: 60.0%

LTE CONFIGURATION:
  • Center frequency: 5.9 GHz
  • Total bandwidth: 10.0 MHz
  • Total Resource Blocks: 50
  • Width per RB: 180.0 kHz

DETAILS BY CHANNEL:
🔴 LTE Channel 1: OCCUPIED
    Frequency: 5895.0-5897.0 MHz
    RBs: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    Confidence: 0.850 [████████░░]
    Energy: 1.00e-06
    Occupancy rate: 80.0%

🟢 LTE Channel 2: FREE
    Frequency: 5897.0-5899.0 MHz
    RBs: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    Confidence: 0.920 [█████████░]
    Energy: 1.00e-07
    Occupancy rate: 20.0%
```

### **Generated Visualizations**
- 📈 Channel occupancy status
- 📊 Confidence level by channel
- 🔋 Average energy by channel
- 📋 Resource Block distribution

## 🔍 **TECHNICAL FEATURES**

### **LTE Signal Detection**
- **Effective bandwidth**: 5-15 MHz (flexible range)
- **OFDMA structure**: Multiple detected subcarriers
- **Spectral uniformity**: > 0.3 (LTE characteristic)
- **Central carrier absence**: < 0.8 (LTE characteristic)
- **Minimum energy**: > 1e6 (significant signal)

### **Resource Block Segmentation**
- **50 total RBs** for 10 MHz
- **180 kHz per RB** (12 subcarriers × 15 kHz)
- **5 analysis channels** (10 RBs per channel)
- **Specific frequencies** per channel

### **Specific Metrics**
- **LTE channel occupancy**
- **Energy per Resource Block**
- **Detection confidence by channel**
- **5-50 Mbps traffic analysis**

## 📁 **GENERATED FILES**

```
results/
├── lte_channel_analysis/
│   └── {experiment_name}_{timestamp}_lte_channel_analysis.json
├── plots/
│   └── {experiment_name}_lte_channels.png
├── metrics/
│   └── {experiment_name}_{timestamp}_complete_results.json
└── logs/
    └── spectrum_sensing_{timestamp}.log
```

## 🧪 **TESTING AND VALIDATION**

### **Test Script**
```bash
python test_lte_analyzer.py
```

### **Demo Script**
```bash
python demo_lte_analysis.py
```

## 🎯 **CHANGE BENEFITS**

1. **Real Analysis**: Uses real LTE signals from dataset
2. **Technical Accuracy**: Based on standard LTE specifications
3. **Clear Structure**: Well-defined Resource Blocks
4. **Specific Metrics**: LTE-adapted analysis
5. **Specialized Visualizations**: LTE-specific graphs
6. **Executive Reports**: Detailed technical information

## 🔧 **ADVANCED CONFIGURATION**

### **Modify Analysis Channels**
```python
# In lte_analyzer.py
self.analysis_channels = {
    1: {'rbs': list(range(0, 8)), 'name': 'LTE Channel 1'},
    2: {'rbs': list(range(8, 16)), 'name': 'LTE Channel 2'},
    # ... customize according to needs
}
```

### **Adjust Detection Criteria**
```python
# In load_data.py
def _is_lte_signal(self, signal_info: Dict) -> bool:
    bandwidth_match = 3 <= bandwidth <= 20  # Wider range
    peaks_match = num_peaks >= 2  # Less strict
    # ... customize criteria
```

## 📞 **SUPPORT**

For questions or issues with LTE analysis:
1. Check logs in `results/logs/`
2. Run `python test_lte_analyzer.py` for diagnosis
3. Verify configuration in `src/lte_analyzer.py`

---

**✅ CHANGE SUCCESSFULLY COMPLETED**

The project now analyzes real LTE signals at 5.9 GHz with Resource Block structure, meeting the boss's requirements and leveraging the real data available in the dataset. 
