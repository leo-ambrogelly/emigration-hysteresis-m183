using DelimitedFiles
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "models", "revised_bifurcation_model.jl"))
include(joinpath(@__DIR__, "..", "parameters", "revised_bifurcation.jl"))
include(joinpath(@__DIR__, "bifurcation_continuation.jl"))
using .RevisedBifurcationModel

const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const RESULTS_DIR = joinpath(PROJECT_ROOT, "Code", "results")
const REVISED_RESULTS = joinpath(RESULTS_DIR, "revised_bifurcation")
const DATA_DIR = joinpath(PROJECT_ROOT, "Code", "data")
const CHECKS = NamedTuple[]

function read_table(path)
    raw, header_raw = readdlm(path, ',', Any; header = true)
    header = vec(String.(header_raw))
    return [
        Dict{String, Any}(header[column] => raw[row, column] for column in eachindex(header))
        for row in axes(raw, 1)
    ]
end

number(value) = value isa Number ? Float64(value) : parse(Float64, value)
number(row, key) = number(row[key])

function record(name, passed, actual, expected, tolerance)
    push!(CHECKS, (
        name = name,
        passed = passed,
        actual = string(actual),
        expected = string(expected),
        tolerance = string(tolerance),
    ))
    println(rpad(name, 68), passed ? "PASS" : "FAIL")
    return passed
end

function check_close(name, actual, expected; atol)
    return record(name, isfinite(actual) && abs(actual - expected) <= atol, actual, expected, atol)
end

function check_true(name, passed, actual = true, expected = true)
    return record(name, passed, actual, expected, "not applicable")
end

function check_file(relative)
    path = joinpath(RESULTS_DIR, relative)
    size = isfile(path) ? filesize(path) : 0
    return check_true("Nonempty figure: " * relative, size > 1024, size, "> 1024 bytes")
end

function verify_figures()
    names = [
        "greek_emigration_series.pdf",
        "greek_emigration_series.svg",
        "greek_emigration_series.png",
        "revised_bifurcation/revised_FI_phase_planes.pdf",
        "revised_bifurcation/revised_FI_phase_planes.svg",
        "revised_bifurcation/revised_FI_phase_planes.png",
        "revised_bifurcation/revised_FB_phase_planes.pdf",
        "revised_bifurcation/revised_FB_phase_planes.svg",
        "revised_bifurcation/revised_FB_phase_planes.png",
        "revised_bifurcation/revised_basin_combined.pdf",
        "revised_bifurcation/revised_basin_combined.svg",
        "revised_bifurcation/revised_basin_combined.png",
        "greece_base_fitted_outcomes.pdf",
        "greece_base_fitted_outcomes.svg",
        "greece_base_fitted_FI_phase_plane.pdf",
        "greece_base_fitted_FI_phase_plane.svg",
        "greece_base_fitted_FB_phase_plane.pdf",
        "greece_base_fitted_FB_phase_plane.svg",
    ]
    for parameter in ("R", "J", "delta"), state in ("", "_I", "_B"), extension in ("svg", "pdf")
        push!(names, "revised_bifurcation/revised_bifurcation_$(parameter)$(state).$(extension)")
    end
    for name in names
        check_file(name)
    end
end

function verify_emigration_data()
    rows = read_table(joinpath(DATA_DIR, "elstat_migration_annual.csv"))
    for (year, expected) in ((2008, 43044), (2011, 106398), (2012, 135073))
        row = only(filter(row -> Int(number(row, "year")) == year, rows))
        check_close("Reported Greek emigration, $year", number(row, "emigration"), expected; atol = 0.0)
    end
    monthly = read_table(joinpath(DATA_DIR, "revised_greece_monthly_2004_2019.csv"))
    annual = read_table(joinpath(DATA_DIR, "revised_greece_annual_2004_2019.csv"))
    check_close("Monthly Greece observation count", length(monthly), 192; atol = 0.0)
    check_close("Annual Greece observation count", length(annual), 16; atol = 0.0)
end

function verify_equilibria()
    rows = read_table(joinpath(REVISED_RESULTS, "revised_equilibria.csv"))
    sort!(rows; by = row -> number(row, "equilibrium"))
    expected = [
        (F = 0.193703181560, I = 0.026064071083, B = 0.780232747358, stability = "stable", e1 = -1.02392645561, e2 = -0.0356920167475),
        (F = 0.253739042475, I = 0.028406188281, B = 0.717854769244, stability = "saddle", e1 = -1.00846316799, e2 = 0.0259127210121),
        (F = 0.752835999325, I = 0.045980989924, B = 0.201183010751, stability = "stable", e1 = -0.957632454273, e2 = -0.0169639002166),
    ]
    check_close("Baseline equilibrium count", length(rows), 3; atol = 0.0)
    for index in 1:3
        row = rows[index]
        target = expected[index]
        for state in (:F, :I, :B)
            check_close("E$index $state", number(row, String(state)), getproperty(target, state); atol = 5e-7)
        end
        check_true("E$index type", string(row["stability"]) == target.stability, row["stability"], target.stability)
        check_close("E$index first allocation eigenvalue", number(row, "eigenvalue_1_real"), target.e1; atol = 5e-8)
        check_close("E$index second allocation eigenvalue", number(row, "eigenvalue_2_real"), target.e2; atol = 5e-8)
        state = [target.F, target.I, target.B]
        full_values = eigvals(full_jacobian(state, revised_parameters, J0, R0))
        nontrivial = sort(filter(value -> abs(value) > 1e-7, full_values); by = real)
        check_close("E$index full-Jacobian eigenvalue 1", real(nontrivial[1]), target.e1; atol = 5e-8)
        check_close("E$index full-Jacobian eigenvalue 2", real(nontrivial[2]), target.e2; atol = 5e-8)
        check_close("E$index conservation eigenvalue", minimum(abs, full_values), 0.0; atol = 1e-7)
    end
    check_close("E1 effective formal payment rate", R0 / expected[1].F, 0.5163; atol = 5e-5)
    check_close("E3 effective formal payment rate", R0 / expected[3].F, 0.1328; atol = 5e-5)
end

function verify_folds()
    specifications = (
        (name = "R", values = (0.0973701714225, 0.123539698207), second = (0.317524, -1.389157), derivative = (-1.0, -1.0)),
        (name = "J", values = (0.239441141142, 1.17959723206), second = (-1.445212, 0.317777), derivative = (0.1208903, 0.00736338)),
        (name = "delta", values = (0.0233467001875, 0.225372567127), second = (0.332771, -0.933572), derivative = (-0.1013203, -0.1213442)),
    )
    lower_revenue_state = nothing
    for specification in specifications
        symbol = specification.name == "delta" ? :δ : Symbol(specification.name)
        rows = read_table(joinpath(REVISED_RESULTS, "revised_bifurcation_$(specification.name)_equilibria.csv"))
        folds = sort(filter(row -> string(row["record"]) == "fold", rows); by = row -> number(row, "parameter_value"))
        branches = filter(row -> string(row["record"]) == "branch", rows)
        check_close("$(specification.name) fold count", length(folds), 2; atol = 0.0)
        check_true("$(specification.name) continuation stability labels", all(row -> string(row["stability"]) in ("stable", "saddle"), branches))
        maximum_residual = maximum(number(row, "residual_inf_norm") for row in branches)
        check_true("$(specification.name) continuation residuals below 1e-8", maximum_residual < 1e-8, maximum_residual, "< 1e-8")
        for index in 1:2
            fold = folds[index]
            parameter_value = number(fold, "parameter_value")
            check_close("$(specification.name) fold $index parameter", parameter_value, specification.values[index]; atol = 5e-7)
            check_true("$(specification.name) fold $index residual below 1e-8", number(fold, "residual_inf_norm") < 1e-8, fold["residual_inf_norm"], "< 1e-8")
            p, hiring, revenue = frozen_parameters(revised_parameters, symbol, parameter_value)
            F = number(fold, "F")
            I = number(fold, "I")
            B = number(fold, "B")
            argument = (revenue / F + p.wB - p.c - p.wF) / p.s
            u = argument >= 0 ? 1 / (1 + exp(-argument)) : exp(argument) / (1 + exp(argument))
            residual(u_value, parameter) = begin
                local_p, local_J, local_R = frozen_parameters(revised_parameters, symbol, parameter)
                branch_revenue(u_value, local_p, local_J) - local_R
            end
            h = 1e-4
            second_derivative = (residual(u + h, parameter_value) - 2residual(u, parameter_value) + residual(u - h, parameter_value)) / h^2
            hp = 1e-6 * max(1, abs(parameter_value))
            parameter_derivative = (residual(u, parameter_value + hp) - residual(u, parameter_value - hp)) / (2hp)
            jacobian = reduced_jacobian([F, I], p, hiring, revenue)
            check_close("$(specification.name) fold $index second derivative", second_derivative, specification.second[index]; atol = 5e-7)
            check_close("$(specification.name) fold $index parameter derivative", parameter_derivative, specification.derivative[index]; atol = 1e-6)
            check_true("$(specification.name) fold $index negative trace", tr(jacobian) < 0, tr(jacobian), "< 0")
            full_values = eigvals(full_jacobian([F, I, B], p, hiring, revenue))
            check_close("$(specification.name) fold $index zero-eigenvalue count", count(value -> abs(value) < 2e-5, full_values), 2; atol = 0.0)
            check_true("$(specification.name) fold $index remaining eigenvalue negative", minimum(real.(full_values)) < 0, minimum(real.(full_values)), "< 0")
            if specification.name == "R" && index == 1
                lower_revenue_state = (F = F, I = I, B = B, R = parameter_value, p = p, trace = tr(jacobian))
            end
        end
    end
    fold = lower_revenue_state
    for (state, expected) in ((:F, 0.2154409793), (:I, 0.0269350405), (:B, 0.7576239802))
        check_close("Lower revenue fold $state", getproperty(fold, state), expected; atol = 5e-10)
    end
    matrix = full_jacobian([fold.F, fold.I, fold.B], fold.p, J0, fold.R)
    expected_matrix = [
        -0.0353470293 0.9000000000 0.0;
        0.0585852218 -0.9624503032 0.0200000000;
        -0.0232381926 0.0624503032 -0.0200000000
    ]
    for index in eachindex(matrix)
        check_close("Lower revenue fold Jacobian entry $index", matrix[index], expected_matrix[index]; atol = 5e-9)
    end
    check_close("Lower revenue fold nonzero characteristic coefficient", fold.trace, -1.0177973325; atol = 5e-9)
end

function verify_basin_switching()
    rows = read_table(joinpath(REVISED_RESULTS, "revised_basin_switching_summary.csv"))
    expected = (
        (name = "hiring", J0 = 0.70, R0 = 0.10, delta = 0.30, lambda = 0.12, rho = 0.05, duration = 16.0, J_low = 0.20, R_high = 0.10, crossing = 17.45629883),
        (name = "revenue", J0 = 0.50, R0 = 0.10, delta = 0.20, lambda = 0.12, rho = 0.05, duration = 16.0, J_low = 0.50, R_high = 0.18, crossing = 15.69165039),
        (name = "combined", J0 = 0.70, R0 = 0.08, delta = 0.10, lambda = 0.12, rho = 0.02, duration = 20.0, J_low = 0.10, R_high = 0.12, crossing = 21.34106445),
    )
    for target in expected
        row = only(filter(row -> string(row["scenario"]) == target.name, rows))
        for field in (:J0, :R0, :delta, :lambda, :rho, :duration, :J_low, :R_high)
            check_close("$(target.name) basin experiment $field", number(row, String(field)), getproperty(target, field); atol = 1e-10)
        end
        check_close("$(target.name) basin crossing time", number(row, "crossing_time"), target.crossing; atol = 5e-4)
        check_close("$(target.name) disturbed-plateau equilibrium count", number(row, "shocked_equilibrium_count"), 1; atol = 0.0)
    end
end

function verify_greece_fit()
    calibration = read_table(joinpath(RESULTS_DIR, "greece_revised_calibration.csv"))
    base = only(filter(row -> string(row["scenario"]) == "base", calibration))
    expected = (
        J0 = 0.27274047116491146,
        F0 = 0.78110315028294541,
        I0 = 0.13784173240287273,
        B0 = 0.081055117314181857,
        R0 = 0.13721132330958036,
    )
    for field in keys(expected)
        check_close("Greece base calibration $field", number(base, String(field)), getproperty(expected, field); atol = 5e-10)
    end
    check_close("Pre-crisis emigration target", number(base, "target_emigration_rate"), 0.008820454724; atol = 5e-13)
    check_close("Greece baseline scalar-scan equilibrium count", number(base, "scan_equilibrium_count"), 1; atol = 0.0)
    check_true("Greece baseline stability", string(base["stability"]) == "stable", base["stability"], "stable")
    fits = read_table(joinpath(RESULTS_DIR, "greece_revised_fit_summary.csv"))
    targets = (
        (scenario = "low", aJ = 0.95, bR = 0.14290938694563879, employment = 5.9595806271476262, emigration = 0.94636683142165035),
        (scenario = "base", aJ = 0.77611459799238158, bR = 0.10500066633233585, employment = 6.2088552084460336, emigration = 0.83432762457769061),
        (scenario = "high", aJ = 0.95, bR = 0.49285853065307073, employment = 8.2259750856870699, emigration = 0.76314845541174681),
    )
    for target in targets
        row = only(filter(row -> string(row["scenario"]) == target.scenario && string(row["model"]) == "combined", fits))
        check_close("$(target.scenario) fitted aJ", number(row, "aJ"), target.aJ; atol = 5e-7)
        check_close("$(target.scenario) fitted bR", number(row, "bR"), target.bR; atol = 5e-7)
        check_close("$(target.scenario) employment RMSE", number(row, "employment_rmse_index_points"), target.employment; atol = 5e-4)
        check_close("$(target.scenario) emigration RMSE", number(row, "emigration_rmse_pp_per_year"), target.emigration; atol = 5e-4)
        check_true("$(target.scenario) combined fit convergence", row["converged"] == true, row["converged"], true)
    end
    no_crisis = only(filter(row -> string(row["scenario"]) == "base" && string(row["model"]) == "no_crisis", fits))
    check_close("No-crisis base employment RMSE", number(no_crisis, "employment_rmse_index_points"), 11.83; atol = 0.005)
    check_close("No-crisis base emigration RMSE", number(no_crisis, "emigration_rmse_pp_per_year"), 1.77; atol = 0.005)
    holdout = read_table(joinpath(RESULTS_DIR, "greece_revised_holdout.csv"))
    fitted = only(filter(row -> string(row["model"]) == "fitted", holdout))
    naive = only(filter(row -> string(row["model"]) == "naive", holdout))
    check_close("Fitted holdout employment RMSE", number(fitted, "holdout_2014_2016_employment_rmse"), 7.65; atol = 0.005)
    check_close("Fitted holdout emigration RMSE", number(fitted, "holdout_2014_2016_emigration_rmse_pp"), 0.86; atol = 0.005)
    check_close("Persistence holdout employment RMSE", number(naive, "holdout_2014_2016_employment_rmse"), 2.85; atol = 0.005)
    check_close("Persistence holdout emigration RMSE", number(naive, "holdout_2014_2016_emigration_rmse_pp"), 0.36; atol = 0.005)
    return expected
end

function verify_greece_path(base)
    rows = read_table(joinpath(RESULTS_DIR, "greece_base_fitted_phase_path.csv"))
    I_values = number.(getindex.(rows, Ref("I")))
    F_values = number.(getindex.(rows, Ref("F")))
    B_values = number.(getindex.(rows, Ref("B")))
    years = number.(getindex.(rows, Ref("year")))
    I_peak, I_index = findmax(I_values)
    F_trough, F_index = findmin(F_values)
    B_peak, B_index = findmax(B_values)
    check_close("Greece informal-employment peak", I_peak, 0.226866; atol = 5e-7)
    check_close("Greece informal-employment peak year", years[I_index], 2015.86; atol = 1e-10)
    check_close("Greece formal-employment trough", F_trough, 0.575452; atol = 5e-7)
    check_close("Greece formal-employment trough year", years[F_index], 2016.39; atol = 1e-10)
    check_close("Greece abroad-share peak", B_peak, 0.201839; atol = 5e-7)
    check_close("Greece abroad-share peak year", years[B_index], 2017.01; atol = 1e-10)
    final_index = findfirst(==(2020.0), years)
    final_state = (F_values[final_index], I_values[final_index], B_values[final_index])
    for (value, expected, state) in zip(final_state, (0.636091, 0.178727, 0.185182), ("F", "I", "B"))
        check_close("Greece 2020 $state", value, expected; atol = 5e-7)
    end
    check_close("Greece 2020 formal-share gap, percentage points", 100 * (base.F0 - final_state[1]), 14.50; atol = 0.005)
    check_close("Greece 2020 abroad-share gap, percentage points", 100 * (final_state[3] - base.B0), 10.41; atol = 0.005)
end

function write_report()
    path = joinpath(RESULTS_DIR, "paper_verification_report.txt")
    passed = count(check -> check.passed, CHECKS)
    failed = length(CHECKS) - passed
    open(path, "w") do io
        println(io, "Paper reproduction verification")
        println(io, "Julia version: ", VERSION)
        println(io, "Architecture: ", Sys.ARCH)
        println(io, "Checks passed: ", passed)
        println(io, "Checks failed: ", failed)
        println(io)
        println(io, "status\tcheck\tactual\texpected\ttolerance")
        for check in CHECKS
            println(io, join((check.passed ? "PASS" : "FAIL", check.name, check.actual, check.expected, check.tolerance), '\t'))
        end
    end
    println("Verification report: ", abspath(path))
    return failed
end

function main()
    empty!(CHECKS)
    verify_figures()
    verify_emigration_data()
    verify_equilibria()
    verify_folds()
    verify_basin_switching()
    base = verify_greece_fit()
    verify_greece_path(base)
    failed = write_report()
    failed == 0 || error("$failed paper-verification checks failed; inspect Code/results/paper_verification_report.txt.")
    println("All ", length(CHECKS), " paper-verification checks passed.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
