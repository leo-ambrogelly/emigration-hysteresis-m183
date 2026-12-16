using DifferentialEquations
using DelimitedFiles
using LinearAlgebra
using Optim
ENV["GKSwstype"] = "100"
using Plots
using Printf
using Statistics
include(joinpath(@__DIR__, "..", "models", "revised_bifurcation_model.jl"))
include(joinpath(@__DIR__, "..", "parameters", "revised_bifurcation.jl"))
include(joinpath(@__DIR__, "..", "parameters", "greece_revised_calibration.jl"))
using .RevisedBifurcationModel
const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DATA_DIR = joinpath(PROJECT_ROOT, "Code", "data")
const RESULTS_DIR = joinpath(PROJECT_ROOT, "Code", "results")
const EMPLOYMENT_SCALE = 0.05
const EMIGRATION_SCALE = 0.01
const EMPLOYMENT_WEIGHT = 0.5
const EMIGRATION_WEIGHT = 0.5
const AJ_UPPER = 0.95
const BR_UPPER = 1.0
const MINIMUM_NET_WAGE = 1e-5
const BOUNDARY_TOLERANCE = 1e-4
const GREECE_BASE_WINDOW = (
    name = :base_window,
    onset = 6.0 + 4.0 / 12.0,
    ramp_up = 1.0,
    acute_end = 9.0 + 9.0 / 12.0,
    recovery_end = 14.0 + 7.5 / 12.0,
)
stable_unit_logistic(x) = x >= 0 ? 1 / (1 + exp(-x)) : exp(x) / (1 + exp(x))
function column_index(header, name)
    index = findfirst(==(name), header)
    isnothing(index) && error("Column $name is missing.")
    return index
end
function load_greece_data()
    monthly_raw, monthly_header_raw = readdlm(
        joinpath(DATA_DIR, "revised_greece_monthly_2004_2019.csv"), ',', Any; header = true,
    )
    annual_raw, annual_header_raw = readdlm(
        joinpath(DATA_DIR, "revised_greece_annual_2004_2019.csv"), ',', Any; header = true,
    )
    monthly_header = vec(String.(monthly_header_raw))
    annual_header = vec(String.(annual_header_raw))
    mc(name) = column_index(monthly_header, name)
    ac(name) = column_index(annual_header, name)
    monthly_dates = String.(monthly_raw[:, mc("date")])
    monthly_years = Int.(monthly_raw[:, mc("year")])
    monthly_t = Float64.(monthly_raw[:, mc("t_mid_years")])
    monthly_employment = Float64.(monthly_raw[:, mc("employment_index_jan2004")])
    annual_years = Int.(annual_raw[:, ac("year")])
    annual_employment = Float64.(annual_raw[:, ac("employment_index_jan2004")])
    annual_emigration = Float64.(annual_raw[:, ac("gross_emigration_per_employed_per_year")])
    annual_start = Float64.(annual_raw[:, ac("t_start_years")])
    annual_end = Float64.(annual_raw[:, ac("t_end_years")])
    target = mean(annual_emigration[(annual_years .>= 2004) .& (annual_years .<= 2008)])
    @assert length(monthly_t) == 192
    @assert length(annual_years) == 16
    @assert annual_start == collect(0.0:15.0)
    @assert annual_end == collect(1.0:16.0)
    @assert abs(target - 0.008820454723820034) < 1e-12
    return (
        monthly_dates = monthly_dates,
        monthly_years = monthly_years,
        monthly_t = monthly_t,
        monthly_employment = monthly_employment,
        annual_years = annual_years,
        annual_employment = annual_employment,
        annual_emigration = annual_emigration,
        annual_start = annual_start,
        annual_end = annual_end,
        target = target,
    )
end
function calibrate_greece_baseline(scenario, target)
    0 < target < scenario.λ || error("The emigration target must lie below lambda.")
    ι = scenario.informal_share
    0 < ι < 1 || error("The initial informal share must lie in (0,1).")
    p0 = greece_scenario_parameters(scenario)
    function moment(u)
        gF = scenario.s * log(u / (1 - u))
        gI = (1 - ι) * gF + ι * (scenario.W - scenario.wI)
        v = stable_unit_logistic(gI / scenario.s)
        return scenario.λ * ((1 - ι) * u + ι * v) - target
    end
    left, right = 1e-8, 1 - 1e-8
    moment(left) < 0 || error("The lower-u bracket does not fall below the target.")
    moment(right) > 0 || error("The upper-u bracket does not exceed the target.")
    for _ in 1:90
        middle = (left + right) / 2
        if moment(middle) > 0
            right = middle
        else
            left = middle
        end
    end
    u = (left + right) / 2
    gF = scenario.s * log(u / (1 - u))
    gI = (1 - ι) * gF + ι * (scenario.W - scenario.wI)
    v = stable_unit_logistic(gI / scenario.s)
    k = ι / (1 - ι)
    J0 = (scenario.δ + scenario.λ * u) / k
    J0 > 0 || error("The derived hiring rate is not positive.")
    p = merge(p0, (J = _ -> J0, R = _ -> 0.0))
    equilibrium = equilibrium_from_u(u, p, J0)
    R0 = equilibrium.R
    R0 > 0 || error("The calibrated baseline revenue is not positive.")
    p = merge(p, (R = _ -> R0,))
    state = [equilibrium.F, equilibrium.I, equilibrium.B]
    all(state .> 0) || error("The calibrated baseline is not interior.")
    net_wage = p.wF - R0 / equilibrium.F
    net_wage > 0 || error("The calibrated baseline net formal wage is not positive.")
    domestic = p.ρ / (p.ρ + target)
    abroad = target / (p.ρ + target)
    @assert abs(equilibrium.F + equilibrium.I - domestic) < 1e-10
    @assert abs(equilibrium.B - abroad) < 1e-10
    @assert abs((1 - ι) * domestic - equilibrium.F) < 1e-10
    @assert abs(ι * domestic - equilibrium.I) < 1e-10
    @assert abs(p.ρ * equilibrium.B / domestic - target) < 1e-10
    residual = norm(reduced_rhs(state[1:2], p, J0, R0), Inf)
    residual < 1e-9 || error("The calibrated baseline equilibrium residual is too large.")
    full_values = eigvals(full_jacobian(state, p, J0, R0))
    nontrivial = filter(value -> abs(value) > 1e-7, full_values)
    length(nontrivial) == 2 || error("Could not separate the conservation eigenvalue.")
    max_real = maximum(real.(nontrivial))
    stability = max_real < 0 ? :stable : (minimum(real.(nontrivial)) > 0 ? :unstable : :saddle)
    scan_equilibria = find_equilibria_scalar(p, J0, R0; scan = 3000)
    return (
        scenario = scenario,
        parameters = p,
        state = state,
        D0 = domestic,
        u0 = u,
        v0 = v,
        J0 = J0,
        R0 = R0,
        net_wage = net_wage,
        target = target,
        residual = residual,
        max_real_nontrivial = max_real,
        stability = stability,
        scan_equilibrium_count = length(scan_equilibria),
    )
end
function crisis_level(t, window)
    window.ramp_up > 0 || error("The ramp duration must be positive.")
    window.acute_end > window.onset + window.ramp_up || error("The crisis window has no plateau.")
    window.recovery_end > window.acute_end || error("The recovery must follow the acute phase.")
    return smoothstep(t, window.onset, window.onset + window.ramp_up) *
        (1 - smoothstep(t, window.acute_end, window.recovery_end))
end
function crisis_parameters(baseline, aJ, bR, window)
    0 <= aJ <= AJ_UPPER || error("The hiring amplitude is outside its bounds.")
    0 <= bR <= BR_UPPER || error("The revenue amplitude is outside its bounds.")
    J(t) = baseline.J0 * (1 - aJ * crisis_level(t, window))
    R(t) = baseline.R0 + bR * crisis_level(t, window)
    return merge(baseline.parameters, (J = J, R = R))
end
function augmented_greece_rhs!(du, u, p, t)
    F, I, B = u[1], u[2], u[3]
    J, R = p.J(t), p.R(t)
    rhs = constant_rhs((F, I, B), p, J, R)
    du[1], du[2], du[3] = rhs
    gF, gI = earnings_gaps(F, I, R, p)
    mF, mI = migration_rates(gF, gI, p)
    du[4] = mF * F + mI * I
    du[5] = F + I
    return nothing
end
function continuous_trajectory_minimum(f; step = 0.01)
    grid = collect(0.0:step:16.0)
    values = f.(grid)
    best_value, best_index = findmin(values)
    best_time = grid[best_index]
    for index in 2:(length(grid) - 1)
        if values[index] <= values[index - 1] && values[index] <= values[index + 1]
            result = optimize(f, grid[index - 1], grid[index + 1], Brent(); iterations = 40)
            if Optim.minimum(result) < best_value
                best_value = Optim.minimum(result)
                best_time = Optim.minimizer(result)
            end
        end
    end
    return best_value, best_time
end
function simulate_greece_prediction(baseline, data, aJ, bR, window; tolerance = 1e-11, keep_solution = false)
    p = crisis_parameters(baseline, aJ, bR, window)
    problem = ODEProblem(augmented_greece_rhs!, vcat(baseline.state, 0.0, 0.0), (0.0, 16.0), p)
    solution = solve(
        problem,
        Vern9(lazy = false);
        abstol = tolerance / 100,
        reltol = tolerance,
        save_everystep = true,
        dense = true,
        maxiters = 5_000_000,
    )
    DifferentialEquations.SciMLBase.successful_retcode(solution.retcode) ||
        error("Greece fit integration failed with retcode $(solution.retcode).")
    monthly_employment = [
        100 * (solution(time)[1] + solution(time)[2]) / baseline.D0
        for time in data.monthly_t
    ]
    annual_employment = Float64[]
    annual_emigration = Float64[]
    for (start_time, end_time) in zip(data.annual_start, data.annual_end)
        start_state = solution(start_time)
        end_state = solution(end_time)
        integrated_emigration = end_state[4] - start_state[4]
        integrated_domestic = end_state[5] - start_state[5]
        integrated_domestic > 0 || error("Nonpositive integrated domestic employment.")
        push!(annual_emigration, integrated_emigration / integrated_domestic)
        push!(annual_employment, 100 * integrated_domestic / baseline.D0 / (end_time - start_time))
    end
    feasibility_grid = collect(0.0:0.01:16.0)
    minimum_state = min(
        minimum(minimum(u[1:3]) for u in solution.u),
        minimum(minimum(solution(time)[1:3]) for time in feasibility_grid),
    )
    conservation_error = max(
        maximum(abs(sum(u[1:3]) - p.N) for u in solution.u),
        maximum(abs(sum(solution(time)[1:3]) - p.N) for time in feasibility_grid),
    )
    wage_function(time) = p.wF - p.R(time) / solution(time)[1]
    minimum_net_wage, minimum_net_wage_time = continuous_trajectory_minimum(wage_function)
    valid = minimum_state > -1e-8 && conservation_error < 1e-7 && minimum_net_wage > MINIMUM_NET_WAGE
    return (
        monthly_employment = monthly_employment,
        annual_employment = annual_employment,
        annual_emigration = annual_emigration,
        minimum_state = minimum_state,
        conservation_error = conservation_error,
        minimum_net_wage = minimum_net_wage,
        minimum_net_wage_time = minimum_net_wage_time,
        feasibility_grid_step = 0.01,
        valid = valid,
        solution = keep_solution ? solution : nothing,
    )
end
function prediction_metrics(prediction, data, train_end = 2019, validation_end = nothing)
    monthly_mask = data.monthly_years .<= train_end
    annual_mask = data.annual_years .<= train_end
    if !isnothing(validation_end)
        monthly_mask = (data.monthly_years .> train_end) .& (data.monthly_years .<= validation_end)
        annual_mask = (data.annual_years .> train_end) .& (data.annual_years .<= validation_end)
    end
    any(monthly_mask) || return (employment = NaN, emigration = NaN)
    employment_rmse = sqrt(mean((
        prediction.monthly_employment[monthly_mask] - data.monthly_employment[monthly_mask]
    ).^2))
    emigration_rmse = 100 * sqrt(mean((
        prediction.annual_emigration[annual_mask] - data.annual_emigration[annual_mask]
    ).^2))
    return (employment = employment_rmse, emigration = emigration_rmse)
end
function greece_objective(x, baseline, data, window; train_end = 2019, tolerance = 1e-11)
    length(x) == 2 || error("The crisis objective expects two amplitudes.")
    if x[1] < 0 || x[1] > AJ_UPPER || x[2] < 0 || x[2] > BR_UPPER
        return 1e12
    end
    prediction = simulate_greece_prediction(baseline, data, x[1], x[2], window; tolerance = tolerance)
    if !prediction.valid
        violation = max(0.0, MINIMUM_NET_WAGE - prediction.minimum_net_wage) +
            max(0.0, -prediction.minimum_state)
        return 1e6 * (1 + violation)
    end
    monthly_mask = data.monthly_years .<= train_end
    annual_mask = data.annual_years .<= train_end
    employment_residuals = (
        prediction.monthly_employment[monthly_mask] / 100 - data.monthly_employment[monthly_mask] / 100
    ) ./ EMPLOYMENT_SCALE
    emigration_residuals = (
        prediction.annual_emigration[annual_mask] - data.annual_emigration[annual_mask]
    ) ./ EMIGRATION_SCALE
    return EMPLOYMENT_WEIGHT * mean(abs2, employment_residuals) +
        EMIGRATION_WEIGHT * mean(abs2, emigration_residuals)
end
function fit_greece_crisis(baseline, data, window; train_end = 2019, keep_profiles = false)
    objective(x) = greece_objective(x, baseline, data, window; train_end = train_end)
    no_loss = objective([0.0, 0.0])
    j_result = optimize(a -> objective([a, 0.0]), 0.0, AJ_UPPER, Brent(); iterations = 100)
    r_result = optimize(b -> objective([0.0, b]), 0.0, BR_UPPER, Brent(); iterations = 100)
    j_point = [Optim.minimizer(j_result), 0.0]
    r_point = [0.0, Optim.minimizer(r_result)]
    if AJ_UPPER - j_point[1] < BOUNDARY_TOLERANCE
        j_point[1] = AJ_UPPER
    end
    if BR_UPPER - r_point[2] < BOUNDARY_TOLERANCE
        r_point[2] = BR_UPPER
    end
    upper_a_result = optimize(b -> objective([AJ_UPPER, b]), 0.0, BR_UPPER, Brent(); iterations = 100)
    upper_a_point = [AJ_UPPER, Optim.minimizer(upper_a_result)]
    profiles = Vector{Vector{Any}}()
    best_point = [0.0, 0.0]
    best_loss = Inf
    function evaluate_point(point)
        loss = objective(point)
        keep_profiles && push!(profiles, Any[point[1], point[2], loss])
        if loss < best_loss
            best_loss = loss
            best_point = copy(point)
        end
        return loss
    end
    for aJ in range(0.0, AJ_UPPER; length = 8), bR in range(0.0, BR_UPPER; length = 9)
        evaluate_point([aJ, bR])
    end
    half_widths = [AJ_UPPER / 7, BR_UPPER / 8]
    for _ in 1:12
        a_values = unique(clamp.(best_point[1] .+ range(-half_widths[1], half_widths[1]; length = 5), 0.0, AJ_UPPER))
        b_values = unique(clamp.(best_point[2] .+ range(-half_widths[2], half_widths[2]; length = 5), 0.0, BR_UPPER))
        for aJ in a_values, bR in b_values
            evaluate_point([aJ, bR])
        end
        half_widths ./= 2
    end
    starts = [copy(best_point), j_point, r_point, upper_a_point]
    interior_starts = [
        [clamp(start[1], 1e-6, AJ_UPPER - 1e-6), clamp(start[2], 1e-6, BR_UPPER - 1e-6)]
        for start in starts
    ]
    local_results = [
        optimize(
            objective,
            [0.0, 0.0],
            [AJ_UPPER, BR_UPPER],
            start,
            Fminbox(NelderMead()),
            Optim.Options(iterations = 250, x_abstol = 1e-7, f_abstol = 1e-10),
        )
        for start in interior_starts
    ]
    candidates = [copy(best_point), j_point, r_point, upper_a_point, [0.0, 0.0]]
    append!(candidates, [Optim.minimizer(result) for result in local_results])
    losses = [objective(point) for point in candidates]
    best_index = argmin(losses)
    best_point = candidates[best_index]
    best_loss = losses[best_index]
    function coordinate_check(point, loss, dimensions)
        for dimension in dimensions, direction in (-1.0, 1.0)
            candidate = copy(point)
            candidate[dimension] = clamp(
                candidate[dimension] + direction * 1e-4,
                dimension == 1 ? 0.0 : 0.0,
                dimension == 1 ? AJ_UPPER : BR_UPPER,
            )
            if candidate[dimension] != point[dimension] && objective(candidate) < loss - 1e-9
                return false
            end
        end
        return true
    end
    j_loss = objective(j_point)
    r_loss = objective(r_point)
    j_converged = Optim.converged(j_result)
    r_converged = Optim.converged(r_result)
    local_converged = any(
        index -> Optim.converged(local_results[index]) &&
            abs(objective(Optim.minimizer(local_results[index])) - best_loss) < 1e-8,
        eachindex(local_results),
    )
    boundary_solution = best_point[1] <= BOUNDARY_TOLERANCE ||
        best_point[1] >= AJ_UPPER - BOUNDARY_TOLERANCE ||
        best_point[2] <= BOUNDARY_TOLERANCE || best_point[2] >= BR_UPPER - BOUNDARY_TOLERANCE
    combined_coordinate_check = coordinate_check(best_point, best_loss, (1, 2))
    no_candidate = (
        model = :no_crisis,
        x = [0.0, 0.0],
        loss = no_loss,
        converged = true,
        local_converged = true,
        coordinate_check_passed = true,
    )
    j_candidate = (
        model = :J_only,
        x = j_point,
        loss = j_loss,
        converged = j_converged && coordinate_check(j_point, j_loss, (1,)),
        local_converged = j_converged,
        coordinate_check_passed = coordinate_check(j_point, j_loss, (1,)),
    )
    r_candidate = (
        model = :R_only,
        x = r_point,
        loss = r_loss,
        converged = r_converged && coordinate_check(r_point, r_loss, (2,)),
        local_converged = r_converged,
        coordinate_check_passed = coordinate_check(r_point, r_loss, (2,)),
    )
    combined_candidate = (
        model = :combined,
        x = best_point,
        loss = best_loss,
        converged = combined_coordinate_check && (local_converged || boundary_solution),
        local_converged = local_converged,
        coordinate_check_passed = combined_coordinate_check,
    )
    return (
        candidates = [no_candidate, j_candidate, r_candidate, combined_candidate],
        profiles = profiles,
        refinement_tolerance = maximum(half_widths),
        local_results = local_results,
    )
end
function format_csv_value(value)
    return value isa AbstractFloat ? @sprintf("%.17g", value) : string(value)
end
function write_csv_rows(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for row in rows
            println(io, join(format_csv_value.(row), ","))
        end
    end
end
function main()
    mkpath(RESULTS_DIR)
    data = load_greece_data()
    calibration_rows = Vector{Vector{Any}}()
    fit_rows = Vector{Vector{Any}}()
    monthly_rows = Vector{Vector{Any}}()
    annual_rows = Vector{Vector{Any}}()
    profile_rows = Vector{Vector{Any}}()
    baselines = Dict{Symbol, Any}()
    fits = Dict{Symbol, Any}()
    predictions = Dict{Symbol, Any}()
    for scenario in GREECE_CALIBRATION_SCENARIOS
        baseline = calibrate_greece_baseline(scenario, data.target)
        baselines[scenario.name] = baseline
        no_prediction = simulate_greece_prediction(baseline, data, 0.0, 0.0, GREECE_BASE_WINDOW)
        pre_metrics = prediction_metrics(no_prediction, data, 2008)
        push!(calibration_rows, Any[
            scenario.name, scenario.informal_share, scenario.W, scenario.wI, scenario.δ,
            scenario.λ, scenario.ρ, scenario.s, data.target, baseline.u0, baseline.v0,
            baseline.J0, baseline.state[1], baseline.state[2], baseline.state[3],
            baseline.R0, baseline.R0 / baseline.state[1], baseline.net_wage,
            baseline.residual, baseline.max_real_nontrivial, baseline.stability,
            baseline.scan_equilibrium_count, pre_metrics.employment, pre_metrics.emigration,
        ])
        fit = fit_greece_crisis(baseline, data, GREECE_BASE_WINDOW; keep_profiles = true)
        fits[scenario.name] = fit
        for row in fit.profiles
            push!(profile_rows, Any[scenario.name, row...])
        end
        for candidate in fit.candidates
            aJ, bR = candidate.x
            prediction = simulate_greece_prediction(baseline, data, aJ, bR, GREECE_BASE_WINDOW)
            metrics = prediction_metrics(prediction, data)
            active_bounds = (
                aJ <= BOUNDARY_TOLERANCE || aJ >= AJ_UPPER - BOUNDARY_TOLERANCE ||
                bR <= BOUNDARY_TOLERANCE || bR >= BR_UPPER - BOUNDARY_TOLERANCE
            )
            near_wage_boundary = prediction.minimum_net_wage <= 1e-3
            push!(fit_rows, Any[
                scenario.name, candidate.model, aJ, bR, candidate.loss, candidate.converged,
                candidate.local_converged, candidate.coordinate_check_passed,
                metrics.employment, metrics.emigration, prediction.minimum_net_wage,
                prediction.conservation_error, active_bounds, near_wage_boundary,
            ])
        end
        best = only(filter(candidate -> candidate.model == :combined, fit.candidates))
        prediction = simulate_greece_prediction(baseline, data, best.x[1], best.x[2], GREECE_BASE_WINDOW)
        predictions[scenario.name] = prediction
        for index in eachindex(data.monthly_t)
            push!(monthly_rows, Any[
                scenario.name, data.monthly_dates[index], data.monthly_years[index],
                data.monthly_t[index], data.monthly_employment[index], prediction.monthly_employment[index],
            ])
        end
        for index in eachindex(data.annual_years)
            push!(annual_rows, Any[
                scenario.name, data.annual_years[index], data.annual_employment[index],
                prediction.annual_employment[index], data.annual_emigration[index],
                prediction.annual_emigration[index],
            ])
        end
        @printf(
            "%s: aJ=%.6f, bR=%.6f, employment RMSE=%.3f index points, emigration RMSE=%.3f pp/year\n",
            scenario.name,
            best.x[1],
            best.x[2],
            prediction_metrics(prediction, data).employment,
            prediction_metrics(prediction, data).emigration,
        )
    end
    base = baselines[:base]
    holdout_fit = fit_greece_crisis(base, data, GREECE_BASE_WINDOW; train_end = 2013)
    holdout_best = only(filter(candidate -> candidate.model == :combined, holdout_fit.candidates))
    holdout_prediction = simulate_greece_prediction(
        base, data, holdout_best.x[1], holdout_best.x[2], GREECE_BASE_WINDOW,
    )
    holdout_train = prediction_metrics(holdout_prediction, data, 2013)
    holdout_validation = prediction_metrics(holdout_prediction, data, 2013, 2016)
    no_prediction = simulate_greece_prediction(base, data, 0.0, 0.0, GREECE_BASE_WINDOW)
    no_validation = prediction_metrics(no_prediction, data, 2013, 2016)
    validation_monthly = (data.monthly_years .> 2013) .& (data.monthly_years .<= 2016)
    validation_annual = (data.annual_years .> 2013) .& (data.annual_years .<= 2016)
    naive_employment_rmse = sqrt(mean((
        data.monthly_employment[validation_monthly] .- data.monthly_employment[data.monthly_years .== 2013][end]
    ).^2))
    naive_emigration_rmse = 100 * sqrt(mean((
        data.annual_emigration[validation_annual] .- data.annual_emigration[data.annual_years .== 2013][end]
    ).^2))
    holdout_rows = Vector{Vector{Any}}([
        Any[:fitted, holdout_best.x[1], holdout_best.x[2], holdout_train.employment,
            holdout_train.emigration, holdout_validation.employment, holdout_validation.emigration],
        Any[:no_crisis, 0.0, 0.0, NaN, NaN, no_validation.employment, no_validation.emigration],
        Any[:naive, NaN, NaN, NaN, NaN, naive_employment_rmse, naive_emigration_rmse],
    ])
    write_csv_rows(
        joinpath(RESULTS_DIR, "greece_revised_calibration.csv"),
        ["scenario", "initial_informal_share", "W_net_foreign_wage", "wI_over_wF", "delta",
            "lambda", "rho", "s", "target_emigration_rate", "u0", "v0", "J0", "F0", "I0",
            "B0", "R0", "R0_over_F0", "net_formal_wage", "equilibrium_residual",
            "max_real_nontrivial_eigenvalue", "stability", "scan_equilibrium_count",
            "pre_crisis_employment_rmse_index_points", "pre_crisis_emigration_rmse_pp_per_year"],
        calibration_rows,
    )
    write_csv_rows(
        joinpath(RESULTS_DIR, "greece_revised_fit_summary.csv"),
        ["scenario", "model", "aJ", "bR", "objective", "converged", "local_converged",
            "coordinate_check_passed", "employment_rmse_index_points",
            "emigration_rmse_pp_per_year", "minimum_net_formal_wage", "conservation_error", "active_bounds",
            "near_wage_boundary"],
        fit_rows,
    )
    write_csv_rows(
        joinpath(RESULTS_DIR, "greece_revised_fit_monthly.csv"),
        ["scenario", "date", "year", "t_mid_years", "observed_employment_index", "fitted_employment_index"],
        monthly_rows,
    )
    write_csv_rows(
        joinpath(RESULTS_DIR, "greece_revised_fit_annual.csv"),
        ["scenario", "year", "observed_employment_index", "fitted_employment_index",
            "observed_emigration_rate", "fitted_emigration_rate"],
        annual_rows,
    )
    write_csv_rows(
        joinpath(RESULTS_DIR, "greece_revised_profile.csv"),
        ["scenario", "aJ", "bR", "objective"], profile_rows,
    )
    write_csv_rows(
        joinpath(RESULTS_DIR, "greece_revised_holdout.csv"),
        ["model", "aJ", "bR", "train_employment_rmse", "train_emigration_rmse_pp",
            "holdout_2014_2016_employment_rmse", "holdout_2014_2016_emigration_rmse_pp"],
        holdout_rows,
    )
    colors = Dict(:low => "#009E73", :base => "#0072B2", :high => "#8C2D40")
    employment_plot = plot(
        title = "Domestic employment",
        ylabel = "Index, January 2004 = 100",
        legend = :topright,
        size = (1000, 800),
        fontfamily = "Helvetica",
        framestyle = :box,
        gridalpha = 0.15,
    )
    emigration_plot = plot(
        title = "Gross emigration proxy",
        xlabel = "Year",
        ylabel = "Percent of employment per year",
        legend = :topright,
        fontfamily = "Helvetica",
        framestyle = :box,
        gridalpha = 0.15,
    )
    plot!(employment_plot, 2004 .+ data.monthly_t,
        data.monthly_employment; color = :black, linewidth = 1.4, label = "Observed")
    scatter!(emigration_plot, data.annual_years .+ 0.5, 100 .* data.annual_emigration;
        color = :black, markersize = 4, label = "Observed")
    for scenario in GREECE_CALIBRATION_SCENARIOS
        name = scenario.name
        prediction = predictions[name]
        plot!(employment_plot, 2004 .+ data.monthly_t,
            prediction.monthly_employment; color = colors[name], linewidth = 1.8, label = String(name))
        plot!(emigration_plot, data.annual_years .+ 0.5, 100 .* prediction.annual_emigration;
            color = colors[name], linewidth = 1.8, label = String(name))
    end
    figure = plot(employment_plot, emigration_plot; layout = (2, 1), size = (1000, 800))
    savefig(figure, joinpath(RESULTS_DIR, "greece_revised_fit_diagnostics.svg"))
    savefig(figure, joinpath(RESULTS_DIR, "greece_revised_fit_diagnostics.png"))
    open(joinpath(RESULTS_DIR, "greece_revised_fit_notes.txt"), "w") do io
        println(io, "Conditional calibration, not a uniquely estimated Greece parameter vector.")
        println(io, "N=wF=1. Only W=wB-c is specified; wB and c are not separately identified.")
        println(io, "The revised model has no unemployment or inactivity state.")
        println(io, "Employment is a domestic F+I proxy; emigration is an all-person gross-flow proxy.")
        println(io, "Employment residual scale: ", EMPLOYMENT_SCALE)
        println(io, "Emigration residual scale: ", EMIGRATION_SCALE, " per year")
        println(io, "Monthly employment and annual emigration receive equal weight after within-series averaging.")
        println(io, "Annual employment is diagnostic and is not a separate objective series.")
        println(io, "ODE solver: Vern9 without saveat; objective reltol=1e-11 and abstol=1e-13.")
        println(io, "Feasibility uses a 0.01-year trajectory grid and Brent refinement around local wage minima.")
        println(io, "Minimum accepted net formal wage: ", MINIMUM_NET_WAGE)
        println(io, "Search uses a full-bound grid, deterministic zoom, and local Nelder-Mead polishing.")
        println(io, "Best-found profiles are not certified global optima; coordinate checks are local diagnostics.")
        println(io, "The 2014-2016 holdout is retrospective validation with a fixed crisis chronology, not a real-time forecast.")
        println(io, "Crisis window: onset=", GREECE_BASE_WINDOW.onset, ", ramp=", GREECE_BASE_WINDOW.ramp_up,
            ", acute_end=", GREECE_BASE_WINDOW.acute_end, ", recovery_end=", GREECE_BASE_WINDOW.recovery_end)
    end
    println("All revised-Greece calibration outputs were written to Code/results.")
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
