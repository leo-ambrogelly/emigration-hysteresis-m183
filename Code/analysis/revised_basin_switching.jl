using DifferentialEquations
using LinearAlgebra
using Plots
using Printf
if !isdefined(@__MODULE__, :RevisedBifurcationModel)
    include(joinpath(@__DIR__, "..", "models", "revised_bifurcation_model.jl"))
    using .RevisedBifurcationModel
end
if !isdefined(@__MODULE__, :J0)
    include(joinpath(@__DIR__, "..", "parameters", "revised_bifurcation.jl"))
end
const SWITCH_START = 6.0
const SWITCH_HORIZON = 220.0
const SWITCH_SPECS = (
    (
        name = :hiring,
        title = "Hiring switch",
        color = "#D73027",
        base = (J = 0.70, R = 0.10, δ = 0.30, λ = 0.12, ρ = 0.05),
        duration = 16.0,
        J_low = 0.20,
        R_high = 0.10,
        kind = :J_only,
    ),
    (
        name = :revenue,
        title = "Revenue switch",
        color = "#C74375",
        base = (J = 0.50, R = 0.10, δ = 0.20, λ = 0.12, ρ = 0.05),
        duration = 16.0,
        J_low = 0.50,
        R_high = 0.18,
        kind = :R_only,
    ),
    (
        name = :combined,
        title = "Combined switch",
        color = "#8C2D40",
        base = (J = 0.70, R = 0.08, δ = 0.10, λ = 0.12, ρ = 0.02),
        duration = 20.0,
        J_low = 0.10,
        R_high = 0.12,
        kind = :combined,
    ),
)
function switch_base_parameters(spec)
    return merge(
        revised_parameters,
        (
            J = t -> spec.base.J,
            R = t -> spec.base.R,
            δ = spec.base.δ,
            λ = spec.base.λ,
            ρ = spec.base.ρ,
        ),
    )
end
function scenario_window(t, duration)
    ramp_up = smoothstep(t, SWITCH_START, SWITCH_START + 2.0)
    ramp_down = 1.0 - smoothstep(t, SWITCH_START + duration - 2.0, SWITCH_START + duration)
    return ramp_up * ramp_down
end
function switch_parameters(spec; disturbed = true)
    base = switch_base_parameters(spec)
    disturbed || return base
    J(t) = spec.base.J + (spec.J_low - spec.base.J) * scenario_window(t, spec.duration)
    R(t) = spec.base.R + (spec.R_high - spec.base.R) * scenario_window(t, spec.duration)
    return merge(base, (J = J, R = R))
end
function solve_switch(parameters, u0; tolerance = 1e-10, horizon = SWITCH_HORIZON)
    solution = solve(
        ODEProblem(revised_model!, u0, (0.0, horizon), parameters),
        Vern9(lazy = false);
        abstol = tolerance / 100,
        reltol = tolerance,
        saveat = 0:0.05:horizon,
        maxiters = 5_000_000,
    )
    DifferentialEquations.SciMLBase.successful_retcode(solution.retcode) ||
        error("Switch integration failed with retcode $(solution.retcode).")
    return solution
end
function state_from_equilibrium(equilibrium)
    return [equilibrium.F, equilibrium.I, equilibrium.B]
end
function nearest_attractor(state, equilibria)
    states = state_from_equilibrium.(equilibria)
    distances = [norm(state - candidate, Inf) for candidate in states]
    index = argmin(distances)
    return index, distances[index]
end
function basin_label(state, base_parameters, equilibria)
    previous_label = nothing
    for horizon in (260.0, 520.0, 1040.0, 2080.0)
        solution = solve(
            ODEProblem(revised_model!, state, (0.0, horizon), base_parameters),
            Vern9(lazy = false);
            abstol = 1e-10,
            reltol = 1e-9,
            saveat = [0.0, horizon],
            maxiters = 5_000_000,
        )
        DifferentialEquations.SciMLBase.successful_retcode(solution.retcode) ||
            error("Baseline basin classification failed with retcode $(solution.retcode).")
        index, distance = nearest_attractor(solution.u[end], equilibria)
        residual = norm(revised_rhs(solution.u[end], base_parameters, horizon), Inf)
        if previous_label == index && distance < 0.02 && residual < 1e-5
            return index
        end
        previous_label = index
    end
    error("Basin classification did not settle after repeated horizon doubling.")
end
function estimate_basin_crossing(solution, base_parameters, equilibria)
    initial_label = basin_label(solution.u[1], base_parameters, equilibria)
    initial_label == 3 || error("The switching scenario must start in the high-F basin.")
    function sampled_crossing(grid)
        previous_t = first(grid)
        previous_label = basin_label(solution(previous_t), base_parameters, equilibria)
        for t in grid[2:end]
            label = basin_label(solution(t), base_parameters, equilibria)
            if label != previous_label
                return previous_t, t
            end
            previous_t = t
            previous_label = label
        end
        return nothing
    end
    crossing = sampled_crossing(0:2.0:220.0)
    crossing === nothing && return NaN
    left, right = crossing
    for _ in 1:12
        middle = (left + right) / 2
        label = basin_label(solution(middle), base_parameters, equilibria)
        if label == initial_label
            left = middle
        else
            right = middle
        end
    end
    return (left + right) / 2
end
function switching_summary_figure(results)
    colors = [result.spec.color for result in results]
    panel = plot(
        title = "Basin switching",
        xlabel = "Time (years)",
        ylabel = "Formal share, F",
        xlims = (0, SWITCH_HORIZON),
        ylims = (0, 0.72),
        legend = :topright,
        size = (1300, 800),
        left_margin = 14 * Plots.mm,
        right_margin = 8 * Plots.mm,
        top_margin = 8 * Plots.mm,
        bottom_margin = 12 * Plots.mm,
        fontfamily = "Helvetica",
        guidefontsize = 12,
        tickfontsize = 10,
        legendfontsize = 9,
        titlefontsize = 14,
        framestyle = :box,
        grid = true,
        gridalpha = 0.15,
    )
    vspan!(panel, [SWITCH_START, maximum(result.spec.duration + SWITCH_START for result in results)]; color = :gray, alpha = 0.07, label = "Disturbance window")
    for result in results
        plot!(
            panel,
            result.solution.t,
            [state[1] for state in result.solution.u];
            color = result.spec.color,
            linewidth = 2.1,
            label = result.spec.title,
        )
        vline!(panel, [SWITCH_START + result.spec.duration]; color = result.spec.color, linestyle = :dot, linewidth = 1.0, alpha = 0.65, label = "")
    end
    for result in results
        scatter!(
            panel,
            [SWITCH_HORIZON],
            [result.solution.u[end][1]];
            markershape = :circle,
            markersize = 5,
            markercolor = result.spec.color,
            markerstrokecolor = :black,
            label = "",
        )
    end
    return panel
end
function scenario_figure(result)
    spec = result.spec
    solution = result.solution
    times = solution.t
    states = reduce(hcat, solution.u)
    state_panel = plot(
        title = spec.title,
        ylabel = "Population share",
        xlims = (0, SWITCH_HORIZON),
        legend = :topright,
        size = (1200, 760),
        left_margin = 14 * Plots.mm,
        right_margin = 8 * Plots.mm,
        top_margin = 8 * Plots.mm,
        bottom_margin = 5 * Plots.mm,
        fontfamily = "Helvetica",
        guidefontsize = 11,
        tickfontsize = 9,
        legendfontsize = 9,
        titlefontsize = 14,
        framestyle = :box,
        grid = true,
        gridalpha = 0.15,
    )
    vspan!(state_panel, [SWITCH_START, SWITCH_START + spec.duration]; color = :gray, alpha = 0.10, label = "")
    for (index, label, color) in ((1, "Formal, F", "#0072B2"), (2, "Informal, I", "#D55E00"), (3, "Abroad, B", "#009E73"))
        plot!(state_panel, times, states[index, :]; label = label, color = color, linewidth = 2.0)
    end
    vline!(state_panel, [SWITCH_START + spec.duration]; color = :gray40, linestyle = :dash, linewidth = 1.0, label = "Recovery")
    input_panel = plot(
        xlabel = "Time (years)",
        ylabel = "Input value",
        xlims = (0, SWITCH_HORIZON),
        legend = :topright,
        left_margin = 14 * Plots.mm,
        right_margin = 8 * Plots.mm,
        top_margin = 4 * Plots.mm,
        bottom_margin = 10 * Plots.mm,
        framestyle = :box,
        grid = true,
        gridalpha = 0.15,
    )
    vspan!(input_panel, [SWITCH_START, SWITCH_START + spec.duration]; color = :gray, alpha = 0.10, label = "")
    plot!(input_panel, times, spec.parameters.J.(times); color = "#0072B2", linewidth = 1.8, label = "J(t)")
    plot!(input_panel, times, spec.parameters.R.(times); color = "#D55E00", linewidth = 1.8, label = "R(t)")
    return plot(state_panel, input_panel; layout = (2, 1), size = (1200, 850))
end
results = NamedTuple[]
for spec in SWITCH_SPECS
    base_parameters = switch_base_parameters(spec)
    equilibria = find_equilibria_scalar(base_parameters, spec.base.J, spec.base.R; scan = 2400)
    length(equilibria) == 3 || error("Each switching baseline must have three interior equilibria.")
    equilibria[1].stability == :stable && equilibria[2].stability == :saddle && equilibria[3].stability == :stable ||
        error("Unexpected baseline stability ordering.")
    high_state = state_from_equilibrium(equilibria[3])
    low_state = state_from_equilibrium(equilibria[1])
    parameters = switch_parameters(spec)
    solution = solve_switch(parameters, high_state)
    control = solve_switch(base_parameters, high_state)
    final_state = solution.u[end]
    control_state = control.u[end]
    final_index, final_distance = nearest_attractor(final_state, equilibria)
    control_index, control_distance = nearest_attractor(control_state, equilibria)
    final_index == 1 || error("The disturbed path did not switch to the low-F equilibrium.")
    control_index == 3 || error("The no-shock control did not remain in the high-F basin.")
    final_distance < 0.005 || error("The final state has not settled near the low-F equilibrium.")
    control_distance < 0.005 || error("The control has not settled near the high-F equilibrium.")
    recovery_time = SWITCH_START + spec.duration
    recovery_state = solution(recovery_time)
    recovery_label = basin_label(recovery_state, base_parameters, equilibria)
    recovery_label == 1 || error("The recovery state is not in the low-F basin.")
    crossing_time = estimate_basin_crossing(solution, base_parameters, equilibria)
    isfinite(crossing_time) || error("Could not locate the effective basin crossing.")
    minimum_state = minimum(reduce(hcat, solution.u))
    minimum_state > -1e-9 || error("A state left the physical simplex.")
    conservation_error = maximum(abs.(sum.(solution.u) .- base_parameters.N))
    conservation_error < 1e-8 || error("Population conservation failed.")
    min_net_wage = minimum(
        base_parameters.wF - parameters.R(t) / max(solution(t)[1], 1e-12)
        for t in solution.t
    )
    min_net_wage > 0 || error("Net formal earnings became nonpositive.")
    mid_shock = SWITCH_START + spec.duration / 2
    shocked_equilibria = find_equilibria(
        base_parameters,
        parameters.J(mid_shock),
        parameters.R(mid_shock),
    )
    tight = solve_switch(parameters, high_state; tolerance = 1e-12)
    maximum(abs.(reduce(hcat, solution.u) - reduce(hcat, tight.u))) < 2e-6 ||
        error("Tight-tolerance integration changed the solution materially.")
    long_solution = solve_switch(parameters, high_state; tolerance = 1e-12, horizon = 440.0)
    long_index, long_distance = nearest_attractor(long_solution.u[end], equilibria)
    long_index == 1 || error("Horizon doubling changed the disturbed final basin.")
    long_distance < 0.005 || error("The disturbed path did not settle near low F by the doubled horizon.")
    final_residual = norm(revised_rhs(long_solution.u[end], base_parameters, 440.0), Inf)
    final_residual < 1e-5 || error("The final state is not close enough to equilibrium.")
    scenario = merge(spec, (parameters = parameters,))
    result = (
        spec = scenario,
        equilibria = equilibria,
        solution = solution,
        control = control,
        final_distance = final_distance,
        control_distance = control_distance,
        recovery_state = recovery_state,
        crossing_time = crossing_time,
        min_net_wage = min_net_wage,
        conservation_error = conservation_error,
        shocked_equilibrium_count = length(shocked_equilibria),
    )
    push!(results, result)
    println("\n", spec.title)
    println("  Baseline parameters: ", spec.base)
    println("  High equilibrium: ", high_state, "; low equilibrium: ", low_state)
    println("  Shock midpoint equilibria: ", length(shocked_equilibria))
    println("  Recovery state: ", recovery_state)
    println("  Effective basin crossing time: ", crossing_time)
    println("  Final state: ", final_state, "; low-F distance: ", final_distance)
    println("  No-shock control: ", control_state, "; high-F distance: ", control_distance)
    println("  Minimum net formal wage: ", min_net_wage)
end
results_directory = joinpath(@__DIR__, "..", "results", "revised_bifurcation")
mkpath(results_directory)
summary_figure = switching_summary_figure(results)
savefig(summary_figure, joinpath(results_directory, "revised_basin_switching.svg"))
for result in results
    figure = scenario_figure(result)
    basename = "revised_basin_$(result.spec.name)"
    savefig(figure, joinpath(results_directory, "$(basename).svg"))
    savefig(figure, joinpath(results_directory, "$(basename).pdf"))
    savefig(figure, joinpath(results_directory, "$(basename).png"))
end
open(joinpath(results_directory, "revised_basin_switching_summary.csv"), "w") do io
    println(io, "scenario,J0,R0,delta,lambda,rho,duration,J_low,R_high,recovery_F,recovery_I,recovery_B,final_F,final_I,final_B,min_net_wage,crossing_time,shocked_equilibrium_count,final_distance_low,control_distance_high")
    for result in results
        spec = result.spec
        @printf(
            io,
            "%s,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%.10g,%.10g\n",
            spec.name,
            spec.base.J,
            spec.base.R,
            spec.base.δ,
            spec.base.λ,
            spec.base.ρ,
            spec.duration,
            spec.J_low,
            spec.R_high,
            result.recovery_state[1],
            result.recovery_state[2],
            result.recovery_state[3],
            result.solution.u[end][1],
            result.solution.u[end][2],
            result.solution.u[end][3],
            result.min_net_wage,
            result.crossing_time,
            result.shocked_equilibrium_count,
            result.final_distance,
            result.control_distance,
        )
    end
end
println("\nAll basin-switching scenarios validated successfully.")
