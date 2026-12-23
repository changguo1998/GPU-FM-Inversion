#!/usr/bin/env julia
#
# preprocess.jl - Budget-constrained virtual trial plan generation.
#
# Reads /strategy from the latest strategy_N.h5, selects axis subsets within
# the trial budget, and atomically writes immutable plan_N.h5 containing /plan.
#
# Usage:
#   DATA_DIR=<dir> [RUN_DIR=<dir>] julia scripts/preprocess.jl

using HDF5

using StageLog

using IO, Search

# === 1. Locate files ===
data_dir = ENV["DATA_DIR"]
run_dir = isempty(strip(get(ENV, "RUN_DIR", ""))) ? data_dir : ENV["RUN_DIR"]
mkpath(run_dir)
StageLog.setup_logger!("preprocess", joinpath(run_dir, "preprocess.log"))

run_status_dir = joinpath(run_dir, "status")
data_status_dir = joinpath(data_dir, "status")
has_strategy(dir) = isdir(dir) && any(f -> occursin(r"^strategy_\d+\.h5$", f), readdir(dir))
strategy_dir = has_strategy(run_status_dir) ? run_status_dir : data_status_dir

strategy_path, iter_n = IO.find_latest_file(strategy_dir, "strategy_")
plan_path = joinpath(run_status_dir, "plan_$(iter_n).h5")

@info "=" ^ 70
@info "preprocess stage started"
@info "  data dir      = $data_dir"
@info "  run dir       = $run_dir"
@info "  strategy file = $strategy_path (iteration $iter_n)"

# === 2. Read the search strategy ===
strategy = IO.read_strategy(strategy_path)

# === 3. Plan the budget and build compact /plan ===
@info "  grid: strike $(length(strategy.strike_indices)) × dip $(length(strategy.dip_indices)) × rake $(length(strategy.rake_indices)), iso $(length(strategy.iso_indices)), clvd $(length(strategy.clvd_indices)), location $(length(strategy.location_indices)), freq $(length(strategy.freq_indices)), duration $(length(strategy.duration_indices))"
full_trial_count = prod((
    max(length(strategy.strike_indices), 1),
    max(length(strategy.dip_indices), 1),
    max(length(strategy.rake_indices), 1),
    max(length(strategy.iso_indices), 1),
    max(length(strategy.clvd_indices), 1),
    max(length(strategy.location_indices), 1),
    max(length(strategy.freq_indices), 1),
    max(length(strategy.duration_indices), 1),
))
budget_text = get(ENV, "FM_TRIAL_BUDGET", "")
budget = if isempty(strip(budget_text))
    full_trial_count
else
    try
        parse(Int, strip(budget_text))
    catch
        error("FM_TRIAL_BUDGET must be a positive integer, got '$budget_text'")
    end
end
budget > 0 || error("FM_TRIAL_BUDGET must be a positive integer, got '$budget_text'")
db_path = joinpath(data_dir, "database.h5")
strike_periodic = if isfile(db_path)
    ps_strike = h5open(f -> Float64.(read(f["/paraspace/strike"])), db_path, "r")
    s_idxs = isempty(strategy.strike_indices) ? Int32[1] : strategy.strike_indices
    Search.is_periodic_strike(ps_strike[s_idxs])
else
    true
end

t0 = time()
sp = Search.budgeted_plan(strategy, budget; strike_periodic = strike_periodic)
io_plan = Search.to_io_plan(sp, strategy.iteration)
n_trials = Search.plan_n_trials(io_plan)
elapsed = time() - t0

budget_label = budget == full_trial_count ? "full ($full_trial_count)" : string(budget)
@info "  trial budget: $budget_label"
@info "  selected axes: strike $(length(io_plan.strike_indices)), dip $(length(io_plan.dip_indices)), rake $(length(io_plan.rake_indices)), iso $(length(io_plan.iso_indices)), clvd $(length(io_plan.clvd_indices)), location $(length(io_plan.location_indices)), freq $(length(io_plan.freq_indices)), duration $(length(io_plan.duration_indices))"
@info "  planned $n_trials virtual trials in $(round(elapsed, digits = 3)) s"

# === 4. Write immutable plan_N.h5 ===
IO.write_plan(plan_path, io_plan)
@info "  wrote /plan to $plan_path"
