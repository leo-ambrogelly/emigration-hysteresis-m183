using DelimitedFiles
using LinearAlgebra
using Plots
using Printf
include(joinpath(@__DIR__, "..", "estimation", "fit_revised_greece.jl"))
const FITTED_VISUAL_RESULTS = joinpath(PROJECT_ROOT, "Code", "results")
const FITTED_VISUAL_PREVIEWS = joinpath(PROJECT_ROOT, "validation", "greece-fitted-previews")
const FITTED_STATE_COLORS = (F = "#0072B2", I = "#D55E00", B = "#009E73")
const FITTED_PATH_COLOR = "#8C2D40"
function load_base_fitted_amplitudes()
    raw, header_raw = readdlm(
        joinpath(RESULTS_DIR, "greece_revised_fit_summary.csv"), ',', Any; header = true,
    )
    header = vec(String.(header_raw))
    c(name) = column_index(header, name)
    row = only(findall(
        index -> Symbol(raw[index, c("scenario")]) == :base && Symbol(raw[index, c("model")]) == :combined,
        axes(raw, 1),
    ))
    return Float64(raw[row, c("aJ")]), Float64(raw[row, c("bR")])
end
function compute_base_fitted_visual_data(; tolerance = 1e-12)
    data = load_greece_data()
    scenario = GREECE_CALIBRATION_SCENARIOS.base
    baseline = calibrate_greece_baseline(scenario, data.target)
    aJ, bR = load_base_fitted_amplitudes()
    prediction = simulate_greece_prediction(
        baseline, data, aJ, bR, GREECE_BASE_WINDOW; tolerance = tolerance, keep_solution = true,
    )
    prediction.valid || error("The fitted path used for the visuals is not feasible.")
    solution = prediction.solution
    times = collect(0.0:0.01:16.0)
    states = [solution(time)[index] for time in times, index in 1:3]
    p = crisis_parameters(baseline, aJ, bR, GREECE_BASE_WINDOW)
    return (
        baseline = baseline,
        aJ = aJ,
        bR = bR,
        parameters = p,
        solution = solution,
        times = times,
        years = 2004 .+ times,
        states = states,
        J = p.J.(times),
        R = p.R.(times),
        prediction = prediction,
    )
end
function padded_limits(values; padding = 0.14, minimum_span = 0.08)
    lower, upper = extrema(values)
    span = max(upper - lower, minimum_span)
    center = (lower + upper) / 2
    half_width = max((upper - lower) / 2 + padding * span, minimum_span / 2)
    return max(0.0, center - half_width), min(1.0, center + half_width)
end
function make_outcomes_figure(visual)
    panels = Plots.Plot[]
    specifications = (
        (1, "(a) Formal employment, F", FITTED_STATE_COLORS.F),
        (2, "(b) Informal employment, I", FITTED_STATE_COLORS.I),
        (3, "(c) Working abroad, B", FITTED_STATE_COLORS.B),
    )
    disturbance_years = (
        2004 + GREECE_BASE_WINDOW.onset,
        2004 + GREECE_BASE_WINDOW.recovery_end,
    )
    for (index, title, color) in specifications
        values = visual.states[:, index]
        baseline_value = visual.baseline.state[index]
        panel = plot(
            title = title,
            titlelocation = :left,
            titlefontsize = 12,
            ylabel = "Population share",
            ylims = padded_limits(vcat(values, baseline_value)),
            xlims = (2004, 2020),
            xticks = 2004:2:2020,
            xformatter = index < 3 ? (_ -> "") : :auto,
            legend = index == 1 ? :bottomleft : false,
            legendfontsize = 9,
            guidefontsize = 11,
            tickfontsize = 10,
            fontfamily = "Helvetica",
            framestyle = :box,
            grid = true,
            gridalpha = 0.12,
            left_margin = 12 * Plots.mm,
            right_margin = 5 * Plots.mm,
            top_margin = 3 * Plots.mm,
            bottom_margin = index == 3 ? 9 * Plots.mm : 1 * Plots.mm,
        )
        vspan!(panel, collect(disturbance_years); color = "#7A7A7A", fillalpha = 0.18, linealpha = 0.0,
            label = index == 1 ? "Disturbance window" : "")
        vline!(panel, disturbance_years; color = :gray60, linestyle = :dot, linewidth = 0.8, label = "")
        hline!(panel, [baseline_value]; color = :gray45, linestyle = :dash, linewidth = 1.3,
            label = index == 1 ? "Frozen baseline" : "")
        plot!(panel, visual.years, values; color = color, linewidth = 2.3,
            label = index == 1 ? "Fitted path" : "")
        index == 3 && xlabel!(panel, "Year")
        push!(panels, panel)
    end
    return plot(panels...; layout = (3, 1), size = (1000, 900), link = :x)
end
function projected_rhs(F, second, p, J, R, coordinates)
    if coordinates == :FI
        I = second
        B = p.N - F - I
        if F <= 0 || I <= 0 || B <= 0
            return (NaN, NaN)
        end
        rhs = constant_rhs((F, I, B), p, J, R)
        return rhs[1], rhs[2]
    else
        B = second
        I = p.N - F - B
        if F <= 0 || I <= 0 || B <= 0
            return (NaN, NaN)
        end
        rhs = constant_rhs((F, I, B), p, J, R)
        return rhs[1], rhs[3]
    end
end
function add_baseline_field!(panel, xlims, ylims, p, J, R, coordinates)
    xs = collect(range(xlims..., length = 11))
    ys = collect(range(ylims..., length = 11))
    positions_x = Float64[]
    positions_y = Float64[]
    arrows_x = Float64[]
    arrows_y = Float64[]
    for x in xs, y in ys
        first_rhs, second_rhs = projected_rhs(x, y, p, J, R, coordinates)
        isfinite(first_rhs) && isfinite(second_rhs) || continue
        magnitude = hypot(first_rhs, second_rhs)
        magnitude > 1e-7 || continue
        length_scale = 0.022 * min(xlims[2] - xlims[1], ylims[2] - ylims[1])
        push!(positions_x, x)
        push!(positions_y, y)
        push!(arrows_x, length_scale * first_rhs / magnitude)
        push!(arrows_y, length_scale * second_rhs / magnitude)
    end
    quiver!(panel, positions_x, positions_y; quiver = (arrows_x, arrows_y),
        color = :gray45, alpha = 0.34, linewidth = 0.9, label = "")
end
function add_zero_contour!(panel, xs, ys, values; color, linestyle)
    nx, ny = length(xs), length(ys)
    for i in 1:(nx - 1), j in 1:(ny - 1)
        x = (xs[i], xs[i + 1], xs[i + 1], xs[i])
        y = (ys[j], ys[j], ys[j + 1], ys[j + 1])
        v = (values[i, j], values[i + 1, j], values[i + 1, j + 1], values[i, j + 1])
        all(isfinite, v) || continue
        crossings = Tuple{Float64, Float64}[]
        for (left, right) in ((1, 2), (2, 3), (3, 4), (4, 1))
            v1, v2 = v[left], v[right]
            if (v1 < 0 && v2 >= 0) || (v2 < 0 && v1 >= 0)
                fraction = v1 == v2 ? 0.5 : v1 / (v1 - v2)
                push!(crossings, (
                    x[left] + fraction * (x[right] - x[left]),
                    y[left] + fraction * (y[right] - y[left]),
                ))
            end
        end
        if length(crossings) == 2
            plot!(panel, first.(crossings), last.(crossings); color = color,
                linestyle = linestyle, linewidth = 1.35, label = "")
        elseif length(crossings) == 4
            for pair in ((1, 2), (3, 4))
                points = crossings[collect(pair)]
                plot!(panel, first.(points), last.(points); color = color,
                    linestyle = linestyle, linewidth = 1.35, label = "")
            end
        end
    end
end
function projected_state(state, coordinates)
    return coordinates == :FI ? (state[1], state[2]) : (state[1], state[3])
end
function add_path_arrows!(panel, visual, coordinates, xlims, ylims)
    arrow_times = (7.0, 8.5, 10.0, 11.5, 13.0, 14.8, 15.5)
    for time in arrow_times
        first_state = visual.solution(time)
        second_state = visual.solution(min(time + 0.08, 16.0))
        x1, y1 = projected_state(first_state, coordinates)
        x2, y2 = projected_state(second_state, coordinates)
        dx, dy = x2 - x1, y2 - y1
        magnitude = hypot(dx, dy)
        magnitude > 1e-9 || continue
        arrow_length = 0.040 * min(xlims[2] - xlims[1], ylims[2] - ylims[1])
        quiver!(panel, [x1], [y1]; quiver = ([arrow_length * dx / magnitude], [arrow_length * dy / magnitude]),
            color = FITTED_PATH_COLOR, linewidth = 1.6, label = "")
    end
end
function make_phase_figure(visual, coordinates)
    path_points = [projected_state(visual.solution(time), coordinates) for time in visual.times]
    path_x, path_y = first.(path_points), last.(path_points)
    baseline_point = projected_state(visual.baseline.state, coordinates)
    xlims = padded_limits(vcat(path_x, baseline_point[1]); minimum_span = 0.12)
    ylims = padded_limits(vcat(path_y, baseline_point[2]); minimum_span = 0.10)
    p = visual.baseline.parameters
    second_label = coordinates == :FI ? "Informal share, I" : "Working-abroad share, B"
    second_nullcline = coordinates == :FI ? "Baseline: dI/dt = 0" : "Baseline: dB/dt = 0"
    second_color = coordinates == :FI ? FITTED_STATE_COLORS.I : FITTED_STATE_COLORS.B
    canvas_height = coordinates == :FI ? 500 : 580
    title = coordinates == :FI ? "Formal–informal" : "Formal–abroad"
    panel = plot(
        title = title,
        titlelocation = :left,
        titlefontsize = 13,
        xlabel = "Formal share, F",
        ylabel = second_label,
        xlims = xlims,
        ylims = ylims,
        aspect_ratio = :equal,
        legend = :topright,
        legendfontsize = 9,
        guidefontsize = 11,
        tickfontsize = 10,
        fontfamily = "Helvetica",
        framestyle = :box,
        grid = true,
        gridalpha = 0.10,
        left_margin = 12 * Plots.mm,
        right_margin = 6 * Plots.mm,
        top_margin = 5 * Plots.mm,
        bottom_margin = 10 * Plots.mm,
        size = (900, canvas_height),
    )
    add_baseline_field!(panel, xlims, ylims, p, visual.baseline.J0, visual.baseline.R0, coordinates)
    xs = collect(range(xlims..., length = 190))
    ys = collect(range(ylims..., length = 190))
    first_values = [projected_rhs(x, y, p, visual.baseline.J0, visual.baseline.R0, coordinates)[1] for x in xs, y in ys]
    second_values = [projected_rhs(x, y, p, visual.baseline.J0, visual.baseline.R0, coordinates)[2] for x in xs, y in ys]
    add_zero_contour!(panel, xs, ys, first_values; color = FITTED_STATE_COLORS.F, linestyle = :solid)
    add_zero_contour!(panel, xs, ys, second_values; color = second_color, linestyle = :solid)
    plot!(panel, path_x, path_y; color = FITTED_PATH_COLOR, linewidth = 2.5, label = "Fitted path")
    add_path_arrows!(panel, visual, coordinates, xlims, ylims)
    plot!(panel, [NaN], [NaN]; color = FITTED_STATE_COLORS.F, linewidth = 1.35, label = "Baseline: dF/dt = 0")
    plot!(panel, [NaN], [NaN]; color = second_color, linewidth = 1.35, label = second_nullcline)
    plot!(panel, [NaN], [NaN]; color = :gray45, linewidth = 1.0, label = "Baseline vector field")
    scatter!(panel, [baseline_point[1]], [baseline_point[2]]; markershape = :circle, markersize = 7,
        markercolor = FITTED_STATE_COLORS.B, markerstrokecolor = :black, label = "Baseline equilibrium")
    recovery_point = projected_state(visual.solution(GREECE_BASE_WINDOW.recovery_end), coordinates)
    final_point = projected_state(visual.solution(16.0), coordinates)
    scatter!(panel, [recovery_point[1]], [recovery_point[2]]; markershape = :square, markersize = 7,
        markercolor = :white, markerstrokecolor = FITTED_PATH_COLOR, markerstrokewidth = 1.4, label = "")
    scatter!(panel, [final_point[1]], [final_point[2]]; markershape = :circle, markersize = 5,
        markercolor = FITTED_PATH_COLOR, markerstrokecolor = FITTED_PATH_COLOR, label = "")
    annotate!(panel, baseline_point[1] + 0.006 * (xlims[2] - xlims[1]),
        baseline_point[2] + 0.035 * (ylims[2] - ylims[1]),
        text("E₀", 10, :bottom, :left))
    annotate!(panel, recovery_point[1] + 0.025 * (xlims[2] - xlims[1]),
        recovery_point[2] + 0.025 * (ylims[2] - ylims[1]),
        text("Inputs restored", 9, :bottom, :left, FITTED_PATH_COLOR))
    annotate!(panel, final_point[1], final_point[2] - 0.035 * (ylims[2] - ylims[1]),
        text("2020", 9, :top, :center, FITTED_PATH_COLOR))
    return panel, (xlims = xlims, ylims = ylims)
end
function main()
    mkpath(FITTED_VISUAL_PREVIEWS)
    visual = compute_base_fitted_visual_data()
    outcomes = make_outcomes_figure(visual)
    FI_phase, FI_limits = make_phase_figure(visual, :FI)
    FB_phase, FB_limits = make_phase_figure(visual, :FB)
    savefig(outcomes, joinpath(FITTED_VISUAL_RESULTS, "greece_base_fitted_outcomes.svg"))
    savefig(outcomes, joinpath(FITTED_VISUAL_RESULTS, "greece_base_fitted_outcomes.pdf"))
    savefig(FI_phase, joinpath(FITTED_VISUAL_RESULTS, "greece_base_fitted_FI_phase_plane.svg"))
    savefig(FI_phase, joinpath(FITTED_VISUAL_RESULTS, "greece_base_fitted_FI_phase_plane.pdf"))
    savefig(FB_phase, joinpath(FITTED_VISUAL_RESULTS, "greece_base_fitted_FB_phase_plane.svg"))
    savefig(FB_phase, joinpath(FITTED_VISUAL_RESULTS, "greece_base_fitted_FB_phase_plane.pdf"))
    savefig(outcomes, joinpath(FITTED_VISUAL_PREVIEWS, "greece_base_fitted_outcomes.png"))
    savefig(FI_phase, joinpath(FITTED_VISUAL_PREVIEWS, "greece_base_fitted_FI_phase_plane.png"))
    savefig(FB_phase, joinpath(FITTED_VISUAL_PREVIEWS, "greece_base_fitted_FB_phase_plane.png"))
    path_rows = [
        Any[visual.years[index], visual.times[index], visual.states[index, 1], visual.states[index, 2],
            visual.states[index, 3], visual.J[index], visual.R[index]]
        for index in eachindex(visual.times)
    ]
    write_csv_rows(
        joinpath(FITTED_VISUAL_RESULTS, "greece_base_fitted_phase_path.csv"),
        ["year", "t", "F", "I", "B", "J", "R"], path_rows,
    )
    println("Base fitted amplitudes: aJ=", visual.aJ, ", bR=", visual.bR)
    println("F-I limits: ", FI_limits, "; F-B limits: ", FB_limits)
    println("Minimum net wage along the visual path: ", visual.prediction.minimum_net_wage)
    println("All base fitted SVGs and QA previews were written.")
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
