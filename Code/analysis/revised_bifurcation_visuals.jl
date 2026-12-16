using DifferentialEquations
using LinearAlgebra
using Plots
using Printf
include(joinpath(@__DIR__, "..", "models", "revised_bifurcation_model.jl"))
include(joinpath(@__DIR__, "..", "parameters", "revised_bifurcation.jl"))
using .RevisedBifurcationModel
include(joinpath(@__DIR__, "revised_basin_switching.jl"))
const basin_results = results
const REVISED_COLORS = (
    F = "#0072B2",
    second_nullcline = "#D55E00",
    solution = ("#009E73", "#B65A9E", "#B07C00"),
    B = "#009E73",
)
gr()
default(
    fontfamily = "Helvetica",
    framestyle = :box,
    guidefontsize = 11,
    tickfontsize = 9,
    legendfontsize = 8,
    titlefontsize = 12,
    grid = true,
    gridalpha = 0.14,
    foreground_color = :black,
    background_color = :white,
)
function solve_revised(parameters, u0; horizon = REVISED_HORIZON, savestep = 0.02)
    problem = ODEProblem(revised_model!, u0, (0.0, horizon), parameters)
    solution = solve(
        problem,
        Vern9(lazy = false);
        abstol = 1e-12,
        reltol = 1e-10,
        saveat = 0:savestep:horizon,
        maxiters = 10_000_000,
    )
    DifferentialEquations.SciMLBase.successful_retcode(solution.retcode) ||
        error("Revised-model integration failed with retcode $(solution.retcode).")
    return solution
end
function legend_canvas(columns)
    return plot(
        framestyle = :none,
        grid = false,
        ticks = :none,
        showaxis = false,
        xlims = (0, 1),
        ylims = (0, 1),
        legend = :top,
        legendcolumns = columns,
        legendfontsize = 9,
        legend_background_color = :transparent,
        legend_foreground_color = :transparent,
        left_margin = 0 * Plots.mm,
        right_margin = 0 * Plots.mm,
        top_margin = 0 * Plots.mm,
        bottom_margin = 0 * Plots.mm,
    )
end
function phase_legend_reference(coordinates)
    panel = legend_canvas(3)
    constraint = coordinates == :FI ? "F + I = 1" : "F + B = 1"
    second_label = coordinates == :FI ? "dI/dt = 0" : "dB/dt = 0"
    plot!(panel, [NaN], [NaN]; color = :gray60, linestyle = :dot, linewidth = 1.0, label = constraint)
    plot!(panel, [NaN], [NaN]; color = REVISED_COLORS.F, linewidth = 1.55, label = "dF/dt = 0")
    plot!(panel, [NaN], [NaN]; color = REVISED_COLORS.second_nullcline, linewidth = 1.55, label = second_label)
    plot!(panel, [NaN], [NaN]; color = :gray35, linestyle = :dash, linewidth = 1.25, label = "Stable manifold")
    scatter!(panel, [NaN], [NaN]; markershape = :circle, markersize = 6, markercolor = "#009E73", markerstrokecolor = :black, label = "Stable equilibrium")
    scatter!(panel, [NaN], [NaN]; markershape = :diamond, markersize = 6, markercolor = "#E69F00", markerstrokecolor = :black, label = "Saddle equilibrium")
    return panel
end
function phase_legend_paths()
    panel = legend_canvas(4)
    for result in basin_results
        plot!(panel, [NaN], [NaN]; color = result.spec.color, linewidth = 2.1, label = result.spec.title)
    end
    scatter!(panel, [NaN], [NaN]; markershape = :utriangle, markersize = 8, markercolor = :transparent, markerstrokecolor = "#B2182B", markerstrokewidth = 1.2, label = "Initial state")
    scatter!(panel, [NaN], [NaN]; markershape = :square, markersize = 5.5, markercolor = :white, markerstrokecolor = "#B2182B", markerstrokewidth = 1.2, label = "Recovery state")
    scatter!(panel, [NaN], [NaN]; markershape = :circle, markersize = 6.5, markercolor = "#B2182B", markerstrokecolor = "#009E73", markerstrokewidth = 1.4, label = "Final state")
    scatter!(panel, [NaN], [NaN]; markershape = :x, markersize = 6, markercolor = :black, markerstrokewidth = 1.2, label = "Basin crossing")
    return panel
end
function original_phase_legend_paths()
    panel = legend_canvas(4)
    for index in 1:3
        plot!(
            panel,
            [NaN],
            [NaN];
            color = REVISED_COLORS.solution[index],
            linewidth = 1.8,
            label = "Trajectory $(index)",
        )
    end
    scatter!(panel, [NaN], [NaN]; markershape = :utriangle, markersize = 5, markercolor = :gray50, markerstrokecolor = :white, label = "Initial state")
    return panel
end
function inputs_legend()
    panel = legend_canvas(3)
    scatter!(
        panel,
        [NaN],
        [NaN];
        markershape = :rect,
        markersize = 8,
        markercolor = :gray80,
        markerstrokecolor = :gray50,
        markerstrokewidth = 0.6,
        label = "Shock window",
    )
    plot!(panel, [NaN], [NaN]; color = :gray45, linestyle = :dash, linewidth = 1.4, label = "Baseline")
    plot!(panel, [NaN], [NaN]; color = "#333333", linewidth = 2.0, label = "Disturbed")
    return panel
end
function phase_rhs(F, second, p, J, R, coordinates)
    if coordinates == :FI
        return constant_rhs((F, second, p.N - F - second), p, J, R)
    end
    return constant_rhs((F, p.N - F - second, second), p, J, R)
end
function add_direction_field!(panel, p, J, R, coordinates; first_panel)
    xs = range(0.065, 0.935; length = 11)
    ys = range(0.065, 0.935; length = 11)
    starts_x = Float64[]
    starts_y = Float64[]
    vectors_x = Float64[]
    vectors_y = Float64[]
    for x in xs, y in ys
        x + y < 0.97 || continue
        rhs = phase_rhs(x, y, p, J, R, coordinates)
        vector = coordinates == :FI ? rhs[1:2] : rhs[[1, 3]]
        magnitude = norm(vector)
        (isfinite(magnitude) && magnitude > 1e-10) || continue
        push!(starts_x, x)
        push!(starts_y, y)
        push!(vectors_x, 0.022 * vector[1] / magnitude)
        push!(vectors_y, 0.022 * vector[2] / magnitude)
    end
    quiver!(
        panel,
        starts_x,
        starts_y;
        quiver = (vectors_x, vectors_y),
        color = :gray45,
        alpha = 0.55,
        linewidth = 0.70,
        label = "",
    )
end
function stable_manifold_paths(p, saddle)
    jac = reduced_jacobian([saddle.F, saddle.I], p, p.J(0.0), p.R(0.0))
    decomposition = eigen(jac)
    stable_index = argmin(real.(decomposition.values))
    stable_vector = real.(decomposition.vectors[:, stable_index])
    saddle_state = [saddle.F, saddle.I, saddle.B]
    paths = Vector{Vector{Vector{Float64}}}()
    for sign in (-1.0, 1.0)
        seed = saddle_state + 1e-7 * sign * vcat(stable_vector, 0.0)
        callback = ContinuousCallback(
            (u, t, integrator) -> minimum(u) <= 1e-7 || maximum(u) > 4.0 * p.N,
            integrator -> terminate!(integrator),
        )
        solution = try
            solve(
                ODEProblem(revised_model!, seed, (0.0, -40.0), p),
                Vern9(lazy = false);
                abstol = 1e-11,
                reltol = 1e-9,
                saveat = 0:-0.02:-40.0,
                callback = callback,
                maxiters = 5_000_000,
            )
        catch
            continue
        end
        length(solution.u) >= 2 && push!(paths, solution.u)
    end
    return paths
end
function add_stable_manifold!(panel, p, saddle, coordinates)
    paths = stable_manifold_paths(p, saddle)
    for path in paths
        states = reduce(hcat, path)
        second = coordinates == :FI ? states[2, :] : states[3, :]
        plot!(
            panel,
            states[1, :],
            second;
            color = :gray35,
            linestyle = :dash,
            linewidth = 1.25,
            label = "",
        )
    end
end
function add_nullclines!(panel, p, J, R, coordinates; first_panel)
    second_label = coordinates == :FI ? "dI/dt = 0" : "dB/dt = 0"
    if first_panel
        plot!(panel, [NaN], [NaN]; color = REVISED_COLORS.F, linewidth = 1.55, label = "dF/dt = 0")
        plot!(panel, [NaN], [NaN]; color = REVISED_COLORS.second_nullcline, linewidth = 1.55, label = second_label)
    end
    xs = range(0.002, 0.998; length = 181)
    ys = range(0.002, 0.998; length = 181)
    first_values = Matrix{Float64}(undef, length(xs), length(ys))
    second_values = similar(first_values)
    for (i, x) in enumerate(xs), (j, y) in enumerate(ys)
        if x + y >= 0.999
            first_values[i, j] = NaN
            second_values[i, j] = NaN
            continue
        end
        rhs = phase_rhs(x, y, p, J, R, coordinates)
        first_values[i, j] = rhs[1]
        second_values[i, j] = coordinates == :FI ? rhs[2] : rhs[3]
    end
    contour!(
        panel,
        xs,
        ys,
        first_values;
        levels = [0.0],
        color = REVISED_COLORS.F,
        linewidth = 1.55,
        colorbar = false,
        label = "",
    )
    contour!(
        panel,
        xs,
        ys,
        second_values;
        levels = [0.0],
        color = REVISED_COLORS.second_nullcline,
        linewidth = 1.55,
        colorbar = false,
        label = "",
    )
end
function add_equilibria!(panel, equilibria, coordinates; first_panel, label_offsets = nothing)
    marker_for = Dict(:stable => :circle, :saddle => :diamond, :unstable => :square)
    color_for = Dict(:stable => "#009E73", :saddle => "#E69F00", :unstable => "#D55E00")
    seen = Set{Symbol}()
    offsets = label_offsets === nothing ? (coordinates == :FI ?
        [(-0.035, 0.035), (0.030, 0.035), (0.030, 0.040)] :
        [(-0.035, 0.025), (0.035, 0.025), (0.030, -0.035)]) : label_offsets
    for (index, equilibrium) in enumerate(equilibria)
        second = coordinates == :FI ? equilibrium.I : equilibrium.B
        show_label = first_panel && !(equilibrium.stability in seen)
        push!(seen, equilibrium.stability)
        scatter!(
            panel,
            [equilibrium.F],
            [second];
            markershape = marker_for[equilibrium.stability],
            markersize = 6.5,
            markercolor = color_for[equilibrium.stability],
            markerstrokecolor = :black,
            markerstrokewidth = 0.8,
            label = show_label ? titlecase(String(equilibrium.stability)) * " equilibrium" : "",
        )
        offset = offsets[index]
        annotate!(
            panel,
            equilibrium.F + offset[1],
            second + offset[2],
            text("E$(index)", 8, :black),
        )
    end
end
function phase_panel(
    scenario_key,
    scenario_label,
    parameters,
    solutions,
    equilibria,
    coordinates;
    show_solutions = true,
)
    first_panel = scenario_key == :undisturbed
    ylabel = coordinates == :FI ? "Informal share, I" : "Workers abroad, B"
    show_xlabel = scenario_key in (:R_only, :JR)
    show_ylabel = scenario_key in (:undisturbed, :J_only)
    constraint_label = coordinates == :FI ? "F + I = 1" : "F + B = 1"
    panel = plot(
        xlabel = show_xlabel ? "Formal share, F" : "",
        ylabel = show_ylabel ? ylabel : "",
        title = scenario_label,
        xlims = (0, 1),
        ylims = (0, 1),
        xticks = 0:0.2:1,
        yticks = 0:0.2:1,
        aspect_ratio = :equal,
        legend = false,
        legend_background_color = :white,
        left_margin = 7 * Plots.mm,
        right_margin = 5 * Plots.mm,
        top_margin = 4 * Plots.mm,
        bottom_margin = 7 * Plots.mm,
    )
    plot!(
        panel,
        [0, 1, 1, 0],
        [1, 0, 1, 1];
        seriestype = :shape,
        color = :gray,
        fillalpha = 0.035,
        linealpha = 0,
        label = "",
    )
    plot!(
        panel,
        [0, 1],
        [1, 0];
        color = :gray60,
        linestyle = :dot,
        linewidth = 1.0,
        label = first_panel ? constraint_label : "",
    )
    add_direction_field!(panel, parameters, J0, R0, coordinates; first_panel = first_panel)
    add_nullclines!(panel, parameters, J0, R0, coordinates; first_panel = first_panel)
    add_stable_manifold!(panel, parameters, equilibria[2], coordinates)
    for (index, solution) in enumerate(solutions)
        show_solutions || continue
        states = reduce(hcat, solution.u)
        second = coordinates == :FI ? states[2, :] : states[3, :]
        plot!(
            panel,
            states[1, :],
            second;
            color = REVISED_COLORS.solution[index],
            linewidth = 1.55,
            alpha = 0.95,
            label = first_panel ? "Trajectory $(index)" : "",
        )
        scatter!(
            panel,
            [states[1, 1]],
            [second[1]];
            markershape = :utriangle,
            markersize = 4.2,
            markercolor = REVISED_COLORS.solution[index],
            markerstrokecolor = :white,
            markerstrokewidth = 0.4,
            label = "",
        )
    end
    add_equilibria!(panel, equilibria, coordinates; first_panel = first_panel)
    return panel
end
function projected_state(state, coordinates)
    return state[1], coordinates == :FI ? state[2] : state[3]
end
function add_path_arrows!(panel, result, coordinates)
    spec = result.spec
    recovery_time = SWITCH_START + spec.duration
    arrow_times = (
        9.0,
        (result.crossing_time + recovery_time) / 2,
        min(SWITCH_HORIZON - 15.0, recovery_time + 20.0),
    )
    for time in arrow_times
        first = result.solution(time)
        second = result.solution(min(time + 0.6, SWITCH_HORIZON))
        x1, y1 = projected_state(first, coordinates)
        x2, y2 = projected_state(second, coordinates)
        dx = x2 - x1
        dy = y2 - y1
        magnitude = hypot(dx, dy)
        magnitude > 1e-8 || continue
        quiver!(
            panel,
            [x1],
            [y1];
            quiver = ([0.042 * dx / magnitude], [0.042 * dy / magnitude]),
            color = spec.color,
            linewidth = 1.6,
            label = "",
        )
    end
end
function switch_phase_panel(result, coordinates)
    spec = result.spec
    p = switch_base_parameters(spec)
    ylabel = coordinates == :FI ? "Informal share, I" : "Workers abroad, B"
    panel = plot(
        xlabel = spec.name in (:revenue, :combined) ? "Formal share, F" : "",
        ylabel = spec.name == :hiring ? ylabel : "",
        title = spec.title,
        xlims = (0, 1),
        ylims = (0, 1),
        xticks = 0:0.2:1,
        yticks = 0:0.2:1,
        aspect_ratio = :equal,
        legend = false,
        left_margin = 7 * Plots.mm,
        right_margin = 5 * Plots.mm,
        top_margin = 6 * Plots.mm,
        bottom_margin = 7 * Plots.mm,
    )
    plot!(panel, [0, 1, 1, 0], [1, 0, 1, 1]; seriestype = :shape, color = :gray, fillalpha = 0.035, linealpha = 0, label = "")
    plot!(panel, [0, 1], [1, 0]; color = :gray60, linestyle = :dot, linewidth = 1.0, label = "")
    add_direction_field!(panel, p, spec.base.J, spec.base.R, coordinates; first_panel = false)
    add_nullclines!(panel, p, spec.base.J, spec.base.R, coordinates; first_panel = false)
    add_stable_manifold!(panel, p, result.equilibria[2], coordinates)
    states = reduce(hcat, result.solution.u)
    second = coordinates == :FI ? states[2, :] : states[3, :]
    plot!(panel, states[1, :], second; color = :white, linewidth = 4.2, alpha = 0.90, label = "")
    path_width = spec.name == :revenue ? 2.7 : 2.35
    plot!(panel, states[1, :], second; color = spec.color, linewidth = path_width, alpha = 0.98, label = "")
    add_path_arrows!(panel, result, coordinates)
    recovery_x, recovery_y = projected_state(result.recovery_state, coordinates)
    scatter!(
        panel,
        [recovery_x],
        [recovery_y];
        markershape = :square,
        markersize = 6.0,
        markercolor = :white,
        markerstrokecolor = spec.color,
        markerstrokewidth = 1.25,
        label = "",
    )
    label_offsets = if coordinates == :FI
        spec.name == :hiring ? [(-0.025, -0.040), (0.030, 0.035), (0.030, 0.040)] :
        spec.name == :revenue ? [(-0.030, -0.040), (0.030, 0.035), (0.030, 0.040)] :
        [(-0.040, 0.025), (0.030, 0.035), (0.030, 0.040)]
    else
        spec.name == :hiring ? [(0.020, 0.045), (0.035, 0.025), (0.030, -0.035)] :
        spec.name == :revenue ? [(-0.040, 0.040), (0.035, 0.025), (0.030, -0.035)] :
        [(-0.035, 0.025), (0.035, 0.025), (0.030, -0.035)]
    end
    add_equilibria!(panel, result.equilibria, coordinates; first_panel = false, label_offsets = label_offsets)
    start_x, start_y = projected_state(result.solution.u[1], coordinates)
    scatter!(
        panel,
        [start_x],
        [start_y];
        markershape = :utriangle,
        markersize = 9.0,
        markercolor = :transparent,
        markerstrokecolor = spec.color,
        markerstrokewidth = 1.25,
        label = "",
    )
    final_x, final_y = projected_state(result.solution.u[end], coordinates)
    scatter!(
        panel,
        [final_x],
        [final_y];
        markershape = :circle,
        markersize = 3.8,
        markercolor = spec.color,
        markerstrokecolor = spec.color,
        markerstrokewidth = 0.4,
        label = "",
    )
    crossing_x, crossing_y = projected_state(result.solution(result.crossing_time), coordinates)
    callout_offsets = Dict(
        (:hiring, :FI) => (-0.075, 0.080),
        (:revenue, :FI) => (0.080, -0.060),
        (:combined, :FI) => (-0.060, 0.090),
        (:hiring, :FB) => (-0.070, -0.070),
        (:revenue, :FB) => (0.090, -0.080),
        (:combined, :FB) => (-0.070, -0.080),
    )
    offset = callout_offsets[(spec.name, coordinates)]
    callout_x = crossing_x + offset[1]
    callout_y = crossing_y + offset[2]
    plot!(panel, [crossing_x, callout_x], [crossing_y, callout_y]; color = :gray20, linewidth = 0.75, label = "")
    scatter!(panel, [crossing_x], [crossing_y]; markershape = :circle, markersize = 2.5, markercolor = :black, label = "")
    scatter!(panel, [callout_x], [callout_y]; markershape = :x, markersize = 6.0, markercolor = :black, markerstrokewidth = 1.15, label = "")
    return panel
end
function phase_plane_figure(scenarios, scenario_solutions, equilibria, coordinates)
    panels = [
        phase_panel(
            :undisturbed,
            "Reference",
            scenarios[:undisturbed],
            scenario_solutions[:undisturbed],
            equilibria,
            coordinates;
            show_solutions = false,
        )
    ]
    append!(panels, [switch_phase_panel(result, coordinates) for result in basin_results])
    coordinate_title = coordinates == :FI ? "F–I dynamics" : "F–B dynamics"
    push!(panels, phase_legend_reference(coordinates))
    push!(panels, phase_legend_paths())
    return plot(
        panels...;
        layout = (@layout [a b; c d; e{0.12h}; f{0.12h}]),
        size = (1500, 1600),
        plot_title = coordinate_title,
        plot_titlefontsize = 15,
        top_margin = 7 * Plots.mm,
    )
end
function original_phase_plane_figure(scenarios, scenario_solutions, equilibria, coordinates)
    panels = [
        phase_panel(key, label, scenarios[key], scenario_solutions[key], equilibria, coordinates; show_solutions = true)
        for (key, label) in REVISED_SCENARIO_ORDER
    ]
    coordinate_title = coordinates == :FI ? "F–I paths" : "F–B paths"
    push!(panels, phase_legend_reference(coordinates))
    push!(panels, original_phase_legend_paths())
    return plot(
        panels...;
        layout = (@layout [a b; c d; e{0.12h}; f{0.10h}]),
        size = (1500, 1600),
        plot_title = coordinate_title,
        plot_titlefontsize = 15,
        top_margin = 7 * Plots.mm,
    )
end
function padded_state_lims(first, second)
    lower = min(minimum(first), minimum(second))
    upper = max(maximum(first), maximum(second))
    padding = max(0.08 * (upper - lower), 0.008)
    return max(0.0, lower - padding), min(1.0, upper + padding)
end
function state_solution_figure(undisturbed, disturbed)
    panels = Plots.Plot[]
    state_names = ("Formal employment", "Informal employment", "Workers abroad")
    colors = (REVISED_COLORS.F, REVISED_COLORS.second_nullcline, REVISED_COLORS.B)
    undisturbed_states = reduce(hcat, undisturbed.u)
    disturbed_states = reduce(hcat, disturbed.u)
    for index in 1:3
        panel = plot(
            title = state_names[index],
            ylabel = "Population share",
            xlims = (0, REVISED_HORIZON),
            ylims = padded_state_lims(undisturbed_states[index, :], disturbed_states[index, :]),
            legend = index == 1 ? :topright : false,
            xformatter = index == 3 ? :auto : (x -> ""),
            left_margin = 14 * Plots.mm,
            right_margin = 5 * Plots.mm,
            top_margin = 1 * Plots.mm,
            bottom_margin = index == 3 ? 8 * Plots.mm : 1 * Plots.mm,
        )
        vspan!(panel, [DISTURBANCE_START, DISTURBANCE_END]; color = :gray, alpha = 0.10, label = "")
        plot!(
            panel,
            undisturbed.t,
            undisturbed_states[index, :];
            color = colors[index],
            linestyle = :dash,
            linewidth = 1.7,
            label = index == 1 ? "Baseline" : "",
        )
        plot!(
            panel,
            disturbed.t,
            disturbed_states[index, :];
            color = colors[index],
            linewidth = 2.1,
            label = index == 1 ? "Disturbed" : "",
        )
        index == 3 && xlabel!(panel, "Time (years)")
        push!(panels, panel)
    end
    return plot(
        panels...;
        layout = (3, 1),
        size = (1250, 1000),
        plot_title = "Combined disturbances",
        plot_titlefontsize = 15,
        top_margin = 5 * Plots.mm,
    )
end
function input_panels(; show_legends = false, standalone = false)
    times = 0:0.02:REVISED_HORIZON
    Jpanel = plot(
        title = "Hiring, J(t)",
        ylabel = "J(t)",
        xlims = (0, REVISED_HORIZON),
        ylims = (0, 1),
        yticks = 0:0.2:1,
        xformatter = standalone ? :auto : (x -> ""),
        legend = show_legends ? :bottomleft : false,
        legend_background_color = :transparent,
        legend_foreground_color = :transparent,
        size = (1200, 520),
        left_margin = 14 * Plots.mm,
        right_margin = 5 * Plots.mm,
        top_margin = 2 * Plots.mm,
        bottom_margin = 7 * Plots.mm,
    )
    vspan!(Jpanel, [DISTURBANCE_START, DISTURBANCE_END]; color = :gray, alpha = 0.13, label = "")
    plot!(Jpanel, times, t -> J0; color = :gray45, linestyle = :dash, linewidth = 1.4, label = show_legends ? "Baseline" : "")
    plot!(Jpanel, times, disturbed_J; color = REVISED_COLORS.F, linewidth = 2.2, label = show_legends ? "Disturbed" : "")
    xlabel!(Jpanel, standalone ? "Time (years)" : "")
    Rpanel = plot(
        title = "Revenue, R(t)",
        ylabel = "R(t)",
        xlims = (0, REVISED_HORIZON),
        ylims = (0, 1.15 * maximum(disturbed_R.(times))),
        legend = show_legends ? :bottomleft : false,
        legend_background_color = :transparent,
        legend_foreground_color = :transparent,
        size = (1200, 520),
        left_margin = 14 * Plots.mm,
        right_margin = 5 * Plots.mm,
        top_margin = 2 * Plots.mm,
        bottom_margin = 8 * Plots.mm,
    )
    vspan!(Rpanel, [DISTURBANCE_START, DISTURBANCE_END]; color = :gray, alpha = 0.13, label = "")
    plot!(Rpanel, times, t -> R0; color = :gray45, linestyle = :dash, linewidth = 1.4, label = show_legends ? "Baseline" : "")
    plot!(Rpanel, times, disturbed_R; color = REVISED_COLORS.second_nullcline, linewidth = 2.2, label = show_legends ? "Disturbed" : "")
    xlabel!(Rpanel, "Time (years)")
    return Jpanel, Rpanel
end
function write_equilibria(path, equilibria)
    open(path, "w") do io
        println(io, "equilibrium,F,I,B,stability,eigenvalue_1_real,eigenvalue_1_imag,eigenvalue_2_real,eigenvalue_2_imag,residual_inf_norm")
        for (index, equilibrium) in enumerate(equilibria)
            values = sort(collect(equilibrium.eigenvalues); by = real)
            @printf(
                io,
                "%d,%.12f,%.12f,%.12f,%s,%.12g,%.12g,%.12g,%.12g,%.6g\n",
                index,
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
end
results_directory = joinpath(@__DIR__, "..", "results", "revised_bifurcation")
mkpath(results_directory)
equilibria = find_equilibria(revised_parameters, J0, R0)
isempty(equilibria) && error("No interior baseline equilibrium converged; inspect parameters before plotting.")
scenarios = revised_scenarios()
scenario_solutions = Dict{Symbol, Vector{Any}}()
for (key, _) in REVISED_SCENARIO_ORDER
    scenario_solutions[key] = [solve_revised(scenarios[key], u0; horizon = 600.0, savestep = 0.15) for u0 in REVISED_INITIAL_CONDITIONS]
end
FI_figure = phase_plane_figure(scenarios, scenario_solutions, equilibria, :FI)
FB_figure = phase_plane_figure(scenarios, scenario_solutions, equilibria, :FB)
savefig(FI_figure, joinpath(results_directory, "revised_FI_phase_planes.svg"))
savefig(FI_figure, joinpath(results_directory, "revised_FI_phase_planes.pdf"))
savefig(FI_figure, joinpath(results_directory, "revised_FI_phase_planes.png"))
savefig(FB_figure, joinpath(results_directory, "revised_FB_phase_planes.svg"))
savefig(FB_figure, joinpath(results_directory, "revised_FB_phase_planes.pdf"))
savefig(FB_figure, joinpath(results_directory, "revised_FB_phase_planes.png"))
original_FI_figure = original_phase_plane_figure(scenarios, scenario_solutions, equilibria, :FI)
original_FB_figure = original_phase_plane_figure(scenarios, scenario_solutions, equilibria, :FB)
savefig(original_FI_figure, joinpath(results_directory, "revised_FI_original_paths.svg"))
savefig(original_FB_figure, joinpath(results_directory, "revised_FB_original_paths.svg"))
undisturbed_solution = solve_revised(scenarios[:undisturbed], REVISED_SOLUTION_INITIAL)
disturbed_solution = solve_revised(scenarios[:JR], REVISED_SOLUTION_INITIAL)
solution_figure = state_solution_figure(undisturbed_solution, disturbed_solution)
savefig(solution_figure, joinpath(results_directory, "revised_solution.svg"))
savefig(solution_figure, joinpath(results_directory, "revised_solution.pdf"))
Jpanel, Rpanel = input_panels()
inputs_figure = plot(
    Jpanel,
    Rpanel,
    inputs_legend();
    layout = (@layout [a; b; c{0.10h}]),
    size = (1250, 830),
    plot_title = "Disturbance inputs",
    plot_titlefontsize = 15,
    top_margin = 4 * Plots.mm,
)
savefig(inputs_figure, joinpath(results_directory, "revised_inputs.svg"))
standalone_J, standalone_R = input_panels(show_legends = true, standalone = true)
savefig(standalone_J, joinpath(results_directory, "revised_J_disturbance.svg"))
savefig(standalone_R, joinpath(results_directory, "revised_R_disturbance.svg"))
write_equilibria(joinpath(results_directory, "revised_equilibria.csv"), equilibria)
println("Revised bifurcation model outputs: ", abspath(results_directory))
for (index, equilibrium) in enumerate(equilibria)
    @printf(
        "E%d: F=%.8f, I=%.8f, B=%.8f; %s; residual=%.3e\n",
        index,
        equilibrium.F,
        equilibrium.I,
        equilibrium.B,
        equilibrium.stability,
        equilibrium.residual,
    )
end
for (key, _) in REVISED_SCENARIO_ORDER, (index, solution) in enumerate(scenario_solutions[key])
    states = reduce(hcat, solution.u)
    conservation_error = maximum(abs.(vec(sum(states; dims = 1)) .- revised_parameters.N))
    minimum_state = minimum(states)
    @printf(
        "%s solution %d: retcode=%s, min(state)=%.3e, conservation error=%.3e\n",
        key,
        index,
        solution.retcode,
        minimum_state,
        conservation_error,
    )
    conservation_error < 1e-8 || error("Population conservation check failed.")
    minimum_state > -1e-9 || error("State left the physical simplex.")
    attractor_index, attractor_distance = nearest_attractor(solution.u[end], equilibria)
    final_residual = norm(revised_rhs(solution.u[end], scenarios[key], solution.t[end]), Inf)
    equilibria[attractor_index].stability == :stable || error("Original path did not approach a stable equilibrium.")
    attractor_distance < 0.005 || error("Original path has not converged by the extended horizon.")
    final_residual < 1e-5 || error("Original path endpoint has a non-negligible vector-field residual.")
    @printf("  convergence: equilibrium=E%d, distance=%.3e, residual=%.3e\n", attractor_index, attractor_distance, final_residual)
end
println("Revised model analysis completed successfully.")
