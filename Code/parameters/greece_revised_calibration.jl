const GREECE_CALIBRATION_SCENARIOS = (
    low = (
        name = :low,
        informal_share = 0.09,
        W = 0.55,
        δ = 0.015,
        λ = 0.15,
        ρ = 0.05,
        s = 0.12,
        wI = 0.40,
    ),
    base = (
        name = :base,
        informal_share = 0.15,
        W = 0.65,
        δ = 0.040,
        λ = 0.08,
        ρ = 0.10,
        s = 0.08,
        wI = 0.55,
    ),
    high = (
        name = :high,
        informal_share = 0.25,
        W = 0.85,
        δ = 0.060,
        λ = 0.03,
        ρ = 0.20,
        s = 0.08,
        wI = 0.70,
    ),
)
function greece_scenario_parameters(scenario)
    return (
        N = 1.0,
        wF = 1.0,
        wI = scenario.wI,
        wB = scenario.W,
        c = 0.0,
        δ = scenario.δ,
        λ = scenario.λ,
        s = scenario.s,
        ρ = scenario.ρ,
        J = t -> 0.9,
        R = t -> 0.1,
    )
end
