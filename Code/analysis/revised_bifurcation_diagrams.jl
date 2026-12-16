using DifferentialEquations
using LinearAlgebra
using Plots
using Printf
include(joinpath(@__DIR__, "..", "models", "revised_bifurcation_model.jl"))
include(joinpath(@__DIR__, "..", "parameters", "revised_bifurcation.jl"))
include(joinpath(@__DIR__, "bifurcation_continuation.jl"))
using .RevisedBifurcationModel
const EQUILIBRIUM_COLORS = Dict(
    :stable => "#009E73",
    :saddle => "#D55E00",
    :unstable => "#C4467A",
)
const BIFURCATION_CONFIGS = (
    (
        name = :R,
        values = range(0.0, 0.14; length = 421),
        base = R0,
        xlabel = "R (normalized wage units)",
        title = "Revenue Bifurcation",
        filename = "revised_bifurcation_R.svg",
        legend = :topright,
        legend_I = :bottomleft,
        legend_B = :topleft,
        ylims_I = (0.018, 0.056),
        yticks_I = 0.02:0.01:0.05,
        fold_label_positions = [(0.080, 0.285), (0.128, 0.565)],
        fold_label_positions_I = [(0.083, 0.0240), (0.127, 0.0430)],
        fold_label_positions_B = [(0.083, 0.715), (0.110, 0.375)],
        decimals = 4,
    ),
    (
        name = :J,
        values = range(0.10, 1.50; length = 501),
        base = J0,
        xlabel = "Hiring rate, J (1/year)",
        title = "Hiring Bifurcation",
        filename = "revised_bifurcation_J.svg",
        legend = :topleft,
        legend_I = :topright,
        legend_B = :bottomleft,
        ylims_I = (0.012, 0.132),
        yticks_I = 0.02:0.02:0.12,
        fold_label_positions = [(0.340, 0.510), (1.080, 0.290)],
        fold_label_positions_I = [(0.190, 0.1230), (1.020, 0.0180)],
        fold_label_positions_B = [(0.400, 0.470), (1.320, 0.680)],
        decimals = 3,
    ),
    (
        name = :δ,
        values = range(0.005, 0.30; length = 501),
        base = revised_parameters.δ,
        xlabel = "Job-loss rate, δ (1/year)",
        title = "Job-Loss Bifurcation",
        filename = "revised_bifurcation_delta.svg",
        legend = :topright,
        legend_I = :topleft,
        legend_B = :bottomright,
        ylims_I = (0.0, 0.135),
        yticks_I = 0.0:0.02:0.12,
        fold_label_positions = [(0.075, 0.300), (0.180, 0.500)],
        fold_label_positions_I = [(0.075, 0.0080), (0.255, 0.1300)],
        fold_label_positions_B = [(0.090, 0.740), (0.250, 0.370)],
        decimals = 3,
    ),
)
gr()
default(
    fontfamily = "DejaVu Sans",
    framestyle = :box,
    guidefontsize = 12,
    tickfontsize = 10,
    legendfontsize = 9,
    titlefontsize = 13,
    grid = true,
    gridalpha = 0.16,
    foreground_color = :black,
    background_color = :white,
)
function format_parameter(value, decimals)
    return @sprintf("%.*f", decimals, value)
end
function state_filename(config, state)
    return state == :F ? config.filename : replace(config.filename, ".svg" => "_$(state).svg")
end
function state_ylabel(state)
    return state == :F ? "Formal share, F*" :
        state == :I ? "Informal share, I*" : "Share abroad, B*"
end
function state_legend(config, state)
    return state == :F ? config.legend : getproperty(config, Symbol("legend_", state))
end
function state_fold_positions(config, state)
    return state == :F ? config.fold_label_positions : getproperty(config, Symbol("fold_label_positions_", state))
end
function state_ylims(config, state)
    return state == :F ? (0, 0.95) : state == :B ? (0, 0.85) : config.ylims_I
end
function state_yticks(config, state)
    return state == :I ? config.yticks_I : 0:0.2:0.8
end
function add_multistable_shading!(panel, scan_results)
    intervals = multistable_intervals(scan_results)
    for (index, interval) in enumerate(intervals)
        vspan!(
            panel,
            collect(interval);
            color = "#7A7A7A",
            alpha = 0.10,
            label = index == 1 ? "Bistable" : "",
        )
    end
end
function add_equilibrium_branches!(panel, scan_results, state)
    segments = stability_segments(scan_results; state = state)
    for stability in (:stable, :saddle, :unstable)
        xs, ys = segments[stability]
        isempty(xs) && continue
        label = stability == :stable ? "Locally stable" : titlecase(String(stability))
        plot!(
            panel,
            xs,
            ys;
            color = EQUILIBRIUM_COLORS[stability],
            linewidth = 2.25,
            label = label,
        )
    end
end
function add_baseline!(panel, parameters, config, state)
    p, J, R = frozen_parameters(parameters, config.name, config.base)
    baseline = find_equilibria_scalar(p, J, R; scan = 2400)
    vline!(
        panel,
        [config.base];
        color = "#3B3B3B",
        linestyle = :dash,
        linewidth = 1.35,
        label = "Baseline",
    )
    for stability in (:stable, :saddle, :unstable)
        points = filter(equilibrium -> equilibrium.stability == stability, baseline)
        isempty(points) && continue
        scatter!(
            panel,
            fill(config.base, length(points)),
            getproperty.(points, state);
            markershape = :circle,
            markersize = 5.5,
            markercolor = EQUILIBRIUM_COLORS[stability],
            markerstrokecolor = :black,
            markerstrokewidth = 0.75,
            label = "",
        )
    end
    return baseline
end
function add_fold_annotations!(panel, folds, config, state)
    positions = state_fold_positions(config, state)
    for (index, fold) in enumerate(folds)
        label_x, label_y = positions[index]
        fold_y = getproperty(fold, state)
        value_text = format_parameter(fold.parameter, config.decimals)
        parameter_name = String(config.name)
        plot!(
            panel,
            [label_x, fold.parameter],
            [label_y, fold_y];
            color = :gray45,
            linewidth = 0.85,
            label = "",
        )
        scatter!(
            panel,
            [fold.parameter],
            [fold_y];
            markershape = :diamond,
            markersize = 7.0,
            markercolor = :black,
            markerstrokecolor = :white,
            markerstrokewidth = 0.5,
            label = index == 1 ? "Fold" : "",
        )
        subscript = index == 1 ? "₁" : "₂"
        annotate!(
            panel,
            label_x,
            label_y,
            text("$(parameter_name)$(subscript) = $(value_text)", 9, :black),
        )
    end
end
function write_branch_data(path, config, scan_results, folds)
    open(path, "w") do io
        println(io, "record,parameter_name,parameter_value,F,I,B,stability,eigenvalue_1_real,eigenvalue_1_imag,eigenvalue_2_real,eigenvalue_2_imag,residual_inf_norm")
        for result in scan_results
            for equilibrium in result.equilibria
                values = sort(collect(equilibrium.eigenvalues); by = real)
                @printf(
                    io,
                    "branch,%s,%.12g,%.12f,%.12f,%.12f,%s,%.12g,%.12g,%.12g,%.12g,%.6g\n",
                    config.name,
                    result.value,
                    equilibrium.F,
                    equilibrium.I,
                    equilibrium.B,
                    equilibrium.stability,
                    real(values[1]),
                    imag(values[1]),
                    real(values[2]),
                    imag(values[2]),
                    equilibrium.residual,
                )
            end
        end
        for fold in folds
            @printf(
                io,
                "fold,%s,%.12g,%.12f,%.12f,%.12f,fold,0,0,0,0,%.6g\n",
                config.name,
                fold.parameter,
                fold.F,
                fold.I,
                fold.B,
                fold.residual,
            )
        end
    end
end
function bifurcation_diagram(parameters, config, results_directory, scan_results, folds, state)
    panel = plot(
        xlabel = config.xlabel,
        ylabel = state_ylabel(state),
        title = config.title,
        xlims = (minimum(config.values), maximum(config.values)),
        ylims = state_ylims(config, state),
        yticks = state_yticks(config, state),
        legend = state_legend(config, state),
        legend_background_color = :white,
        size = (1300, 650),
        left_margin = 14 * Plots.mm,
        right_margin = 8 * Plots.mm,
        top_margin = 5 * Plots.mm,
        bottom_margin = 10 * Plots.mm,
    )
    add_multistable_shading!(panel, scan_results)
    add_equilibrium_branches!(panel, scan_results, state)
    baseline = add_baseline!(panel, parameters, config, state)
    add_fold_annotations!(panel, folds, config, state)
    filename = state_filename(config, state)
    savefig(panel, joinpath(results_directory, filename))
    savefig(panel, joinpath(results_directory, replace(filename, ".svg" => ".pdf")))
    return panel, baseline, filename
end
results_directory = joinpath(@__DIR__, "..", "results", "revised_bifurcation")
mkpath(results_directory)
diagram_results = Dict{Tuple{Symbol, Symbol}, NamedTuple}()
for config in BIFURCATION_CONFIGS
    scan_results = scan_parameter(revised_parameters, config.name, config.values; scan = 2400)
    folds = find_folds(revised_parameters, config.name, scan_results; scan = 2400)
    length(folds) == 2 || @warn "Expected two folds in the selected range" parameter = config.name folds = folds
    all(fold -> fold.converged, folds) || error("A fold failed numerical refinement; no figure was saved.")
    data_path = joinpath(results_directory, replace(config.filename, ".svg" => "_equilibria.csv"))
    write_branch_data(data_path, config, scan_results, folds)
    for state in (:F, :I, :B)
        panel, baseline, filename = bifurcation_diagram(
            revised_parameters,
            config,
            results_directory,
            scan_results,
            folds,
            state,
        )
        diagram_results[(config.name, state)] = (
            panel = panel,
            baseline = baseline,
            folds = folds,
            scan_results = scan_results,
        )
        println("  Saved ", joinpath(results_directory, filename))
    end
    baseline = diagram_results[(config.name, :F)].baseline
    println("\n", config.title)
    println("  Base ", config.name, " = ", config.base, "; equilibria: ", [
        (
            F = round(e.F; digits = 6),
            I = round(e.I; digits = 6),
            B = round(e.B; digits = 6),
            stability = e.stability,
        ) for e in baseline
    ])
    for fold in folds
        @printf(
            "  Fold: %s = %.10f, F = %.10f, I = %.10f, B = %.10f, |det| = %.3e, residual = %.3e\n",
            config.name,
            fold.parameter,
            fold.F,
            fold.I,
            fold.B,
            abs(fold.determinant),
            fold.residual,
        )
    end
end
println("\nAll revised F, I, and B bifurcation diagrams completed successfully.")
