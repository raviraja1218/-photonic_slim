#!/bin/bash

echo "============================================================"
echo "PHASE 2 RESULTS VERIFICATION"
echo "============================================================"
echo ""

# Color codes
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

# Function to check file
check_file() {
    if [ -f "$1" ]; then
        echo -e "  ${GREEN}✅${NC} $(basename "$1")"
        return 0
    else
        echo -e "  ${RED}❌${NC} $1"
        return 1
    fi
}

echo "📁 Task 1: Thermal Crosstalk"
echo "----------------------------------------"
check_file "results/phase2/thermal/Ph2_Thermal_Coupling_Matrix.npy"
check_file "figures/phase2/Ph2_Thermal_Coupling_Heatmap.png"
check_file "results/phase2/thermal/Ph2_Thermal_Crosstalk_Profile.csv"
echo ""

echo "📁 Task 2: Noise Models"
echo "----------------------------------------"
check_file "results/phase2/noise/Ph2_Quantization_Levels.csv"
check_file "results/phase2/noise/Ph2_Noise_Impact_Test.npy"
check_file "figures/phase2/Ph2_Noise_Models.png"
echo ""

echo "📁 Task 3: Accuracy Crash"
echo "----------------------------------------"
check_file "results/phase2/noise/Ph2_Accuracy_Crash_Log.txt"
check_file "figures/phase2/Ph2_Noise_Impact_Confusion.png"
echo ""

echo "📁 Task 4-6: PINN Training"
echo "----------------------------------------"
LATEST_RUN=$(ls -td results/phase2/pinn/run_* 2>/dev/null | head -1)
if [ -n "$LATEST_RUN" ]; then
    echo -e "  ${GREEN}✅${NC} Latest run: $(basename "$LATEST_RUN")"
    check_file "$LATEST_RUN/Ph2_Best_PINN_Model.pt"
    check_file "$LATEST_RUN/Ph2_Training_Curves.png"
    check_file "$LATEST_RUN/Ph2_Extinction_Ratio_Recovery.csv"
else
    echo -e "  ${RED}❌${NC} No PINN training runs found"
fi
check_file "figures/phase2/Ph2_Training_Curves.png"
echo ""

echo "📁 Task 7: Ablation Study"
echo "----------------------------------------"
check_file "results/phase2/pinn/Ph2_Ablation_Comparison.csv"
check_file "figures/phase2/Ph2_Ablation_Figure.png"
echo ""

echo "============================================================"
echo "✅ Phase 2 execution complete!"
echo "============================================================"
