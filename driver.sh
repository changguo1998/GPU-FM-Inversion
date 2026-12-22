#!/usr/bin/env bash
set -euo pipefail

# Pipeline Orchestration for Focal Mechanism Inversion
#
# Stages: input (once) → loop: [preprocess → forward → assess] → output → report
#
# assess.jl writes .decision.txt: non-empty = continue, empty = converged → output.jl
# Usage: bash driver.sh --data-dir <dir> [--trial-budget <N>] [--magnitude-method <method>]

help() {
    echo "Usage: bash driver.sh --data-dir <dir> [--trial-budget <N>] [--magnitude-method <method>]"
}

# Defaults
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
CALL_FORWARD="${FM_FORWARD_EXE:-$SCRIPT_DIR/forward/build/forward}"
DATA_DIR=""
TRIAL_BUDGET=""
MAGNITUDE_METHOD=""
LOG_FILE=""

# Parse CLI
while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir)
            [[ $# -ge 2 ]] || {
                help >&2
                exit 1
            }
            DATA_DIR="$2"
            shift 2
            ;;
        --trial-budget)
            [[ $# -ge 2 ]] || {
                help >&2
                exit 1
            }
            TRIAL_BUDGET="$2"
            shift 2
            ;;
        --magnitude-method)
            [[ $# -ge 2 ]] || {
                help >&2
                exit 1
            }
            MAGNITUDE_METHOD="$2"
            shift 2
            ;;
        -h | --help)
            help
            exit 0
            ;;
        *)
            help >&2
            exit 1
            ;;
    esac
done

# Logging helpers (color-aware, tee to LOG_FILE)
if [[ -t 1 && -z ${NO_COLOR:-} ]]; then
    _WHITE=$'\033[0;37m'
    _YELLOW=$'\033[0;33m'
    _RED=$'\033[0;31m'
    _END=$'\033[0m'
else
    _WHITE=""
    _YELLOW=""
    _RED=""
    _END=""
fi

# Internal message formatter
_msg() {
    local level color txt line
    level="$1"
    color="$2"
    shift 2
    txt="$*"
    line="[$(date '+%F %T')] ${color}${level}: ${txt}${_END}"
    if [[ -n "$LOG_FILE" && -f "$LOG_FILE" ]]; then
        printf '%s\n' "$line" | tee -a "$LOG_FILE"
    else
        printf '%s\n' "$line"
    fi
}

info() {
    _msg "INFO" "$_WHITE" "$@"
}

warn() {
    _msg "WARN" "$_YELLOW" "$@"
}

error() {
    _msg " ERR" "$_RED" "$@" >&2
}

if [[ -z "$DATA_DIR" ]]; then
    error "data directory not specified"
    exit 1
fi

if [[ ! -d "$DATA_DIR" ]]; then
    error "data directory not found: $DATA_DIR"
    exit 1
fi

CONFIG_FILE="$DATA_DIR/config.jl"
if [[ ! -f "$CONFIG_FILE" ]]; then
    error "config file not found: $CONFIG_FILE"
    exit 1
fi

LOG_FILE="$DATA_DIR/driver.log"
ASSESS_DECISION_FILE="$DATA_DIR/.decision.txt"
DATABASE_H5="$DATA_DIR/database.h5"
STATUS_DIR="$DATA_DIR/status"

JULIA_PROJECT="$SCRIPT_DIR"
if [[ -f "$DATA_DIR/Project.toml" ]]; then
    JULIA_PROJECT="$DATA_DIR"
fi
JULIA_THREADS="${FM_JULIA_THREADS:-auto}"
CMD_CALL_JULIA=(julia "--threads=$JULIA_THREADS" "--project=$JULIA_PROJECT")

mkdir -p "$STATUS_DIR"
: > "$LOG_FILE"
: > "$ASSESS_DECISION_FILE"

if [[ -f "$DATABASE_H5" ]]; then
    warn "database.h5 already exists"
fi

# Main pipeline

export DATA_DIR
if [[ -n "$TRIAL_BUDGET" ]]; then
    export FM_TRIAL_BUDGET="$TRIAL_BUDGET"
    info "trial budget: $TRIAL_BUDGET"
fi
if [[ -n "$MAGNITUDE_METHOD" ]]; then
    export FM_MAGNITUDE_METHOD="$MAGNITUDE_METHOD"
    info "magnitude method: $MAGNITUDE_METHOD"
fi

# Stage 1: input (once)
info "input"
"${CMD_CALL_JULIA[@]}" "$SCRIPT_DIR/scripts/input.jl" "$CONFIG_FILE"
if [[ -f "$DATA_DIR/status_0.h5" ]]; then
    mv "$DATA_DIR/status_0.h5" "$STATUS_DIR/"
else
    error "failed to generate status_0.h5"
    exit 1
fi
iteration=1
# Loop: preprocess → forward → assess (at least one iteration).
# assess writes $ASSESS_DECISION_FILE: non-empty = continue, empty = converged.
while true; do
    STATUS_FILE="$(find "$STATUS_DIR" -maxdepth 1 -type f -name 'status_*.h5' -print 2> /dev/null | sort -V | tail -1 || true)"
    if [[ -z "$STATUS_FILE" ]]; then
        error "no status file found in $STATUS_DIR"
        exit 1
    fi

    info "($iteration) preprocess"
    "${CMD_CALL_JULIA[@]}" "$SCRIPT_DIR/scripts/preprocess.jl"

    info "($iteration) forward"
    "$CALL_FORWARD" "$DATABASE_H5" "$STATUS_FILE"

    info "($iteration) assess"
    "${CMD_CALL_JULIA[@]}" "$SCRIPT_DIR/scripts/assess.jl" "$DATABASE_H5" "$STATUS_FILE"

    if [[ ! -f "$ASSESS_DECISION_FILE" || -z "$(cat "$ASSESS_DECISION_FILE")" ]]; then
        info "assess converged — stopping after iteration $iteration"
        break
    fi
    ((iteration += 1))
done

# Stage 5: output
info "output"
"${CMD_CALL_JULIA[@]}" "$SCRIPT_DIR/scripts/output.jl"

# Stage 6: human-readable report
info "report"
"${CMD_CALL_JULIA[@]}" "$SCRIPT_DIR/scripts/report.jl"

info "complete"
