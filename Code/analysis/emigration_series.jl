using DelimitedFiles
using Plots

const EMIGRATION_DATA = joinpath(@__DIR__, "..", "data", "elstat_migration_annual.csv")
const EMIGRATION_RESULTS = joinpath(@__DIR__, "..", "results")

function main()
    raw, header_raw = readdlm(EMIGRATION_DATA, ',', Any; header = true)
    header = vec(String.(header_raw))
    year_column = findfirst(==("year"), header)
    emigration_column = findfirst(==("emigration"), header)
    years = Int.(raw[:, year_column])
    emigration = Float64.(raw[:, emigration_column]) ./ 1000
    selected = (years .>= 2004) .& (years .<= 2019)
    years = years[selected]
    emigration = emigration[selected]
    color = "#236B73"
    panel = plot(
        xlabel = "Year",
        ylabel = "Gross emigration (thousands)",
        xlims = (2003.6, 2019.4),
        ylims = (0, 160),
        xticks = [2004, 2008, 2012, 2016, 2019],
        yticks = 0:50:150,
        legend = false,
        size = (1000, 430),
        fontfamily = "Helvetica",
        guidefontsize = 14,
        tickfontsize = 13,
        framestyle = :axes,
        grid = :y,
        gridalpha = 0.22,
        foreground_color = :black,
        background_color = :white,
        left_margin = 12 * Plots.mm,
        right_margin = 5 * Plots.mm,
        top_margin = 4 * Plots.mm,
        bottom_margin = 9 * Plots.mm,
    )
    vspan!(panel, [2010, 2013]; color = "#E9ECEB", alpha = 0.75, label = "")
    plot!(panel, years, emigration; color = color, linewidth = 2.0, fillrange = 0.0, fillalpha = 0.07, label = "")
    scatter!(panel, years, emigration; color = color, markersize = 4.0, markerstrokecolor = color, label = "")
    annotate!(panel, 2007.7, 50.0, text("43,044", 12, :black))
    annotate!(panel, 2011.7, 143.0, text("135,073", 12, :black))
    annotate!(panel, 2011.5, 13.0, text("Crisis years", 11, "#596361"))
    mkpath(EMIGRATION_RESULTS)
    savefig(panel, joinpath(EMIGRATION_RESULTS, "greek_emigration_series.pdf"))
    savefig(panel, joinpath(EMIGRATION_RESULTS, "greek_emigration_series.svg"))
    savefig(panel, joinpath(EMIGRATION_RESULTS, "greek_emigration_series.png"))
    println("Greek emigration figure written to ", abspath(EMIGRATION_RESULTS))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
