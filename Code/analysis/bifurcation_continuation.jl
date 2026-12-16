using LinearAlgebra
function frozen_parameters(parameters, name::Symbol, value)
    J = parameters.J(0.0)
    R = parameters.R(0.0)
    if name == :J
        J = value
    elseif name == :R
        R = value
    else
        parameters = merge(parameters, NamedTuple{(name,)}((value,)))
    end
    return parameters, J, R
end
function scan_parameter(parameters, name::Symbol, values; scan = 1600)
    results = NamedTuple[]
    for value in values
        p, J, R = frozen_parameters(parameters, name, value)
        equilibria = find_equilibria_scalar(p, J, R; scan = scan)
        push!(results, (value = value, equilibria = equilibria))
    end
    return results
end
function equilibrium_count_brackets(scan_results)
    brackets = NamedTuple[]
    for (left, right) in zip(scan_results[1:end-1], scan_results[2:end])
        left_count = length(left.equilibria)
        right_count = length(right.equilibria)
        if left_count != right_count
            push!(brackets, (
                left = left.value,
                right = right.value,
                left_count = left_count,
                right_count = right_count,
                left_result = left,
                right_result = right,
            ))
        end
    end
    return brackets
end
function narrow_count_bracket(parameters, name, bracket; iterations = 45, scan = 1600)
    left = bracket.left
    right = bracket.right
    left_count = bracket.left_count
    right_count = bracket.right_count
    for _ in 1:iterations
        middle = (left + right) / 2
        p, J, R = frozen_parameters(parameters, name, middle)
        middle_count = length(find_equilibria_scalar(p, J, R; scan = scan))
        if middle_count == left_count
            left = middle
        elseif middle_count == right_count
            right = middle
        else
            if abs(middle_count - left_count) <= abs(middle_count - right_count)
                left = middle
                left_count = middle_count
            else
                right = middle
                right_count = middle_count
            end
        end
    end
    left_result = only([r for r in scan_parameter(parameters, name, [left]; scan = scan)])
    right_result = only([r for r in scan_parameter(parameters, name, [right]; scan = scan)])
    return (
        left = left,
        right = right,
        left_count = left_count,
        right_count = right_count,
        left_result = left_result,
        right_result = right_result,
    )
end
function closest_equilibrium_pair(result)
    equilibria = result.equilibria
    length(equilibria) >= 2 || throw(ArgumentError("A fold seed requires two equilibria."))
    best = (equilibria[1], equilibria[2])
    best_distance = abs(equilibria[1].F - equilibria[2].F)
    for first in 1:length(equilibria)-1, second in first+1:length(equilibria)
        distance = abs(equilibria[first].F - equilibria[second].F)
        if distance < best_distance
            best = (equilibria[first], equilibria[second])
            best_distance = distance
        end
    end
    return best
end
function refine_fold(parameters, name::Symbol, initial_bracket; scan = 1600)
    narrowed = narrow_count_bracket(parameters, name, initial_bracket; scan = scan)
    bracket = initial_bracket
    seed_result = bracket.left_count >= bracket.right_count ? bracket.left_result : bracket.right_result
    first, second = closest_equilibrium_pair(seed_result)
    u = (first.u + second.u) / 2
    value = (narrowed.left + narrowed.right) / 2
    function fold_residual(u_value, parameter_value)
        p, J, R = frozen_parameters(parameters, name, parameter_value)
        revenue(u) = branch_revenue(u, p, J) - R
        h = 1e-5
        derivative = (revenue(min(1 - 1e-10, u_value + h)) - revenue(max(1e-10, u_value - h))) /
            (min(1 - 1e-10, u_value + h) - max(1e-10, u_value - h))
        return [revenue(u_value), derivative]
    end
    converged = false
    residual_norm = Inf
    for _ in 1:35
        residual = fold_residual(u, value)
        residual_norm = norm(residual, Inf)
        if residual_norm < 2e-10
            converged = true
            break
        end
        jacobian = Matrix{Float64}(undef, 2, 2)
        hu = 2e-6
        hp = 2e-7 * max(1, abs(value))
        jacobian[:, 1] .= (fold_residual(u + hu, value) - fold_residual(u - hu, value)) ./ (2hu)
        jacobian[:, 2] .= (fold_residual(u, value + hp) - fold_residual(u, value - hp)) ./ (2hp)
        direction = try
            -(jacobian \ residual)
        catch
            break
        end
        all(isfinite, direction) || break
        accepted = false
        step = 1.0
        for _ in 1:30
            candidate_u = u + step * direction[1]
            candidate_value = value + step * direction[2]
            inside = 1e-9 < candidate_u < 1 - 1e-9 &&
                bracket.left - 1e-6 <= candidate_value <= bracket.right + 1e-6
            if inside && norm(fold_residual(candidate_u, candidate_value), Inf) < residual_norm
                u = candidate_u
                value = candidate_value
                accepted = true
                break
            end
            step /= 2
        end
        accepted || break
    end
    p, J, R = frozen_parameters(parameters, name, value)
    branch = equilibrium_from_u(u, p, J)
    jacobian = reduced_jacobian([branch.F, branch.I], p, J, R)
    determinant = det(jacobian)
    state_residual = norm(reduced_rhs([branch.F, branch.I], p, J, R), Inf)
    h = 1e-4
    revenue(u_value) = branch_revenue(u_value, p, J) - R
    second_derivative = (revenue(u + h) - 2revenue(u) + revenue(u - h)) / h^2
    hp = 1e-6 * max(1, abs(value))
    function revenue_at_parameter(parameter_value)
        p_parameter, J_parameter, R_parameter = frozen_parameters(parameters, name, parameter_value)
        return branch_revenue(u, p_parameter, J_parameter) - R_parameter
    end
    parameter_derivative = (revenue_at_parameter(value + hp) - revenue_at_parameter(value - hp)) / (2hp)
    trace = tr(jacobian)
    return (
        parameter = value,
        F = branch.F,
        I = branch.I,
        B = branch.B,
        u = u,
        determinant = determinant,
        second_derivative = second_derivative,
        parameter_derivative = parameter_derivative,
        trace = trace,
        residual = state_residual,
        derivative_residual = residual_norm,
        converged = converged && abs(determinant) < 2e-5 &&
            abs(second_derivative) > 1e-5 && abs(parameter_derivative) > 1e-8 &&
            abs(trace) > 1e-6 && state_residual < 1e-8,
    )
end
function find_folds(parameters, name::Symbol, scan_results; scan = 1600)
    folds = NamedTuple[]
    for bracket in equilibrium_count_brackets(scan_results)
        fold = refine_fold(parameters, name, bracket; scan = scan)
        fold.converged || @warn "Fold refinement did not meet all tolerances" parameter = name fold = fold
        if isempty(folds) || all(abs(fold.parameter - existing.parameter) > 1e-5 for existing in folds)
            push!(folds, fold)
        end
    end
    sort!(folds; by = fold -> fold.parameter)
    return folds
end
function stability_segments(scan_results; state = :F, jump_tolerance = 0.08)
    segments = Dict{Symbol, Tuple{Vector{Float64}, Vector{Float64}}}()
    for stability in (:stable, :saddle, :unstable)
        segments[stability] = (Float64[], Float64[])
    end
    for (left, right) in zip(scan_results[1:end-1], scan_results[2:end])
        used = Set{Int}()
        for first in left.equilibria
            candidates = [
                (index, equilibrium) for (index, equilibrium) in enumerate(right.equilibria)
                if !(index in used) && equilibrium.stability == first.stability
            ]
            isempty(candidates) && continue
            index, second = argmin(pair -> abs(pair[2].F - first.F), candidates)
            abs(second.F - first.F) <= jump_tolerance || continue
            push!(used, index)
            xs, ys = segments[first.stability]
            append!(xs, (left.value, right.value, NaN))
            append!(ys, (getproperty(first, state), getproperty(second, state), NaN))
        end
    end
    return segments
end
function multistable_intervals(scan_results)
    intervals = Tuple{Float64, Float64}[]
    start = nothing
    previous = nothing
    for result in scan_results
        if length(result.equilibria) >= 3
            start === nothing && (start = result.value)
        elseif start !== nothing
            push!(intervals, (start, previous))
            start = nothing
        end
        previous = result.value
    end
    start !== nothing && push!(intervals, (start, previous))
    return intervals
end
