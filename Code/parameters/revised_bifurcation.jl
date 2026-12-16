const J0 = 0.90
const R0 = 0.10
const REVISED_HORIZON = 40.0
const DISTURBANCE_START = 6.0
const DISTURBANCE_END = 20.0
revised_parameters = (
    N = 1.0,
    wF = 1.00,
    wI = 0.55,
    wB = 0.65,
    c = 0.00,
    δ = 0.05,
    λ = 0.08,
    s = 0.08,
    ρ = 0.02,
    J = t -> J0,
    R = t -> R0,
)
function smoothstep(t, left, right)
    left < right || throw(ArgumentError("smoothstep requires left < right"))
    x = clamp((t - left) / (right - left), 0.0, 1.0)
    return x^3 * (10 - 15x + 6x^2)
end
function smooth_window(t)
    ramp_up = smoothstep(t, DISTURBANCE_START, DISTURBANCE_START + 2.0)
    ramp_down = 1.0 - smoothstep(t, DISTURBANCE_END - 2.0, DISTURBANCE_END)
    return ramp_up * ramp_down
end
disturbed_J(t) = J0 - 0.35 * smooth_window(t)
disturbed_R(t) = R0 + 0.06 * smooth_window(t)
const REVISED_SCENARIO_ORDER = (
    (:undisturbed, "Baseline"),
    (:J_only, "Hiring only"),
    (:R_only, "Revenue only"),
    (:JR, "Combined"),
)
function revised_scenarios()
    return (
        undisturbed = merge(revised_parameters, (J = t -> J0, R = t -> R0)),
        J_only = merge(revised_parameters, (J = disturbed_J, R = t -> R0)),
        R_only = merge(revised_parameters, (J = t -> J0, R = disturbed_R)),
        JR = merge(revised_parameters, (J = disturbed_J, R = disturbed_R)),
    )
end
const REVISED_INITIAL_CONDITIONS = (
    [0.65, 0.25, 0.10],
    [0.35, 0.45, 0.20],
    [0.15, 0.30, 0.55],
)
const REVISED_SOLUTION_INITIAL = [0.60, 0.25, 0.15]
