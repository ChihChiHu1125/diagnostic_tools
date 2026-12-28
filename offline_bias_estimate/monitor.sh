#!/usr/bin/env bash
#
# compile_satbias.sh
#
# Compile bias-coefficient CSVs across a range of cycle times into one CSV.
#
# Source files (one per cycle):
#   /scratch/users/industry/nea/hucc/regional_mpasjedi/hucc_lgetkf_Hourly_AHI_allsky_BC_post_cnst_allsamples/CyclingDA/2024<mmddhh>/dbOut/satbias_ahi-cld_himawari9.csv
#
# Cycle range: 2024-09-16 18Z through 2024-09-21 18Z, every 3 hours.
#
# Usage:
#   ./compile_satbias.sh [-v VARIABLE[,VARIABLE...]] [-o OUTFILE]
#
#   -v VARIABLE   Column(s) to extract, comma-separated for more than one. One of:
#                   bias_total, bias_constant, beta_constant, beta_variance_constant
#                 (default: beta_constant)
#                 Example: -v beta_constant,bias_total
#   -o OUTFILE    Output CSV path (default: compiled_<VARIABLE(s)>.csv)
#   -h            Show this help
#
# Output format (long/tidy):
#   datetime,channel,obs_num,<VARIABLE1>[,<VARIABLE2>...]
#   2024091618,8,4361,-1.4006050273319615
#   ...
#
set -euo pipefail
exp_tag="hucc_3dvar_regional_vbal_rttov_AllSky_AHI_allch_VarBC_constant"

BASE_DIR="/scratch/users/industry/nea/hucc/regional_mpasjedi/${exp_tag}/CyclingDA"
SENSOR_FILE="satbias_ahi-cld_himawari9.csv"
 
START="2024091615"   # YYYYMMDDHH
END="2024092106"     # YYYYMMDDHH
STEP_HOURS=3
 
VAR_CSV="beta_var_constant"
OUTFILE=""
 
usage() {
    grep '^#' "$0" | sed -e 's/^#!\/.*//' -e 's/^# \{0,1\}//'
    exit 0
}
 
while getopts ":v:o:h" opt; do
    case "$opt" in
        v) VAR_CSV="$OPTARG" ;;
        o) OUTFILE="$OPTARG" ;;
        h) usage ;;
        \?) echo "Unknown option: -$OPTARG" >&2; exit 1 ;;
        :) echo "Option -$OPTARG requires an argument" >&2; exit 1 ;;
    esac
done
 
# split the requested variable list on commas
IFS=',' read -r -a VARS <<< "$VAR_CSV"
 
if [ -z "$OUTFILE" ]; then
    OUTFILE="compiled_$(IFS=_; echo "${VARS[*]}").csv"
fi
 
echo "datetime,channel,obs_num,${VAR_CSV}" > "$OUTFILE"
 
current_epoch=$(date -d "${START:0:8} ${START:8:2}:00:00" +%s)
end_epoch=$(date -d "${END:0:8} ${END:8:2}:00:00" +%s)
 
n_ok=0
n_missing=0
 
while [ "$current_epoch" -le "$end_epoch" ]; do
    full="$(date -d "@$current_epoch" +%Y%m%d%H)"
    mmddhh="${full:4:6}"   # strip the year -> MMDDHH, matches directory naming
 
    infile="${BASE_DIR}/${full}/dbOut/${SENSOR_FILE}"
 
    if [ ! -f "$infile" ]; then
        echo "Warning: file not found, skipping: $infile" >&2
        n_missing=$((n_missing + 1))
        current_epoch=$((current_epoch + STEP_HOURS * 3600))
        continue
    fi
 
    # find which column number holds each requested variable, from the header
    header=$(head -1 "$infile")
    col_idx_list=()
    for v in "${VARS[@]}"; do
        idx=$(echo "$header" | tr ',' '\n' | grep -nx "$v" | cut -d: -f1)
        if [ -z "$idx" ]; then
            echo "Error: column '$v' not found in $infile" >&2
            exit 1
        fi
        col_idx_list+=("$idx")
    done
    col_idx_csv=$(IFS=,; echo "${col_idx_list[*]}")
 
    tail -n +2 "$infile" | awk -F',' -v dt="$mmddhh" -v cols="$col_idx_csv" '
        BEGIN { n = split(cols, idx, ",") }
        {
            line = dt "," $1 "," $2
            for (i = 1; i <= n; i++) { line = line "," $(idx[i]) }
            print line
        }' >> "$OUTFILE"
 
    n_ok=$((n_ok + 1))
    current_epoch=$((current_epoch + STEP_HOURS * 3600))
done
 
echo "Done: merged ${n_ok} file(s) (skipped ${n_missing}), output: $OUTFILE"
