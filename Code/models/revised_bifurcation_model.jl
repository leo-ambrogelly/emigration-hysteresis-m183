module RevisedBifurcationModel
using LinearAlgebra
export revised_model!,
    revised_rhs,
    constant_rhs,
    reduced_rhs,
    reduced_jacobian,
    full_jacobian,
    earnings_gaps,
    migration_rates,
    equilibrium_from_u,
    branch_revenue,
    find_equilibria_scalar,
    find_equilibria
function logistic(x)
    if x >= 0
        return 1 / (1 + exp(-x))
    end
    z = exp(x)
    return z / (1 + z)
end
safe_denominator(x) = max(x, 1e-12)
function earnings_gaps(F, I, R, p)
    Fsafe = safe_denominator(F)
    domestic = safe_denominator(F + I)
    formal_net_wage = p.wF - R / Fsafe
    expected_home_earnings = (p.wF * F - R + p.wI * I) / domestic
    gF = (p.wB - p.c) - formal_net_wage
    gI = (p.wB - p.c) - expected_home_earnings
    return gF, gI
end
function migration_rates(gF, gI, p)
    return p.λ * logistic(gF / p.s), p.λ * logistic(gI / p.s)
end
function constant_rhs(u, p, J, R)
    F, I, B = u
    gF, gI = earnings_gaps(F, I, R, p)
    mF, mI = migration_rates(gF, gI, p)
    dF = J * I - p.δ * F - mF * F
    dI = p.δ * F - J * I - mI * I + p.ρ * B
    dB = mF * F + mI * I - p.ρ * B
    return [dF, dI, dB]
end
function revised_rhs(u, p, t)
    return constant_rhs(u, p, p.J(t), p.R(t))
end
function revised_model!(du, u, p, t)
    du .= revised_rhs(u, p, t)
    return nothing
end
function reduced_rhs(x, p, J, R)
    F, I = x
    B = p.N - F - I
    rhs = constant_rhs((F, I, B), p, J, R)
    return rhs[1:2]
end
function full_jacobian(u, p, J, R)
    F, I, B = u
    gF, gI = earnings_gaps(F, I, R, p)
    mF, mI = migration_rates(gF, gI, p)
    qF = logistic(gF / p.s) * (1 - logistic(gF / p.s)) / p.s
    qI = logistic(gI / p.s) * (1 - logistic(gI / p.s)) / p.s
    L = F + I
    ΓF = R + (p.wF - p.wI) * I
    ΓI = R - (p.wF - p.wI) * F
    return [
        -p.δ - mF + p.λ * R * qF / F                         J                                      0.0;
        p.δ + p.λ * I * qI * ΓF / L^2    -J - mI + p.λ * I * qI * ΓI / L^2                       p.ρ;
        mF - p.λ * R * qF / F - p.λ * I * qI * ΓF / L^2     mI - p.λ * I * qI * ΓI / L^2          -p.ρ
    ]
end
function reduced_jacobian(x, p, J, R; step = 1e-6)
    jac = Matrix{Float64}(undef, 2, 2)
    for column in 1:2
        h = step * max(1, abs(x[column]))
        xp = copy(x)
        xm = copy(x)
        xp[column] += h
        xm[column] -= h
        jac[:, column] .= (reduced_rhs(xp, p, J, R) .- reduced_rhs(xm, p, J, R)) ./ (2h)
    end
    return jac
end
function newton_equilibrium(start, p, J, R; tolerance = 1e-11, maxiter = 80)
    x = collect(Float64, start)
    boundary = 1e-10 * p.N
    for _ in 1:maxiter
        residual = reduced_rhs(x, p, J, R)
        residual_norm = norm(residual, Inf)
        if residual_norm < tolerance
            return x, true, residual_norm
        end
        jac = reduced_jacobian(x, p, J, R)
        all(isfinite, jac) || return x, false, residual_norm
        direction = try
            -(jac \ residual)
        catch
            return x, false, residual_norm
        end
        all(isfinite, direction) || return x, false, residual_norm
        accepted = false
        step = 1.0
        for _ in 1:35
            candidate = x + step .* direction
            inside = candidate[1] > boundary &&
                candidate[2] > boundary &&
                candidate[1] + candidate[2] < p.N - boundary
            if inside
                candidate_norm = norm(reduced_rhs(candidate, p, J, R), Inf)
                if candidate_norm < residual_norm
                    x = candidate
                    accepted = true
                    break
                end
            end
            step /= 2
        end
        accepted || return x, false, norm(reduced_rhs(x, p, J, R), Inf)
    end
    residual_norm = norm(reduced_rhs(x, p, J, R), Inf)
    return x, residual_norm < tolerance, residual_norm
end
function classify_eigenvalues(eigenvalues; tolerance = 1e-7)
    real_parts = real.(eigenvalues)
    if maximum(real_parts) < -tolerance
        return :stable
    elseif minimum(real_parts) > tolerance
        return :unstable
    end
    return :saddle
end
function equilibrium_from_u(u, p, J)
    0 < u < 1 || throw(ArgumentError("The equilibrium coordinate u must lie in (0, 1)."))
    J > 0 || throw(ArgumentError("The equilibrium parameterization requires J > 0."))
    p.ρ > 0 || throw(ArgumentError("The equilibrium parameterization requires rho > 0."))
    W = p.wB - p.c
    gF = p.s * log(u / (1 - u))
    phi = gF - W + p.wF
    k = (p.δ + p.λ * u) / J
    q = 1 / (1 + k)
    gI = q * gF + (1 - q) * (W - p.wI)
    v = logistic(gI / p.s)
    D = 1 + k + (p.λ / p.ρ) * (u + k * v)
    F = p.N / D
    I = k * F
    B = p.N - F - I
    R = F * phi
    return (F = F, I = I, B = B, R = R, u = u, v = v)
end
branch_revenue(u, p, J) = equilibrium_from_u(u, p, J).R
function logit(u)
    return log(u / (1 - u))
end
function scalar_bisection(f, left, right; iterations = 70)
    fleft = f(left)
    fright = f(right)
    fleft * fright <= 0 || throw(ArgumentError("Scalar root bracket does not change sign."))
    for _ in 1:iterations
        middle = (left + right) / 2
        fmiddle = f(middle)
        if fmiddle == 0
            return middle
        elseif fleft * fmiddle < 0
            right = middle
            fright = fmiddle
        else
            left = middle
            fleft = fmiddle
        end
    end
    return (left + right) / 2
end
function find_equilibria_scalar(p, J, R; scan = 1600)
    R >= 0 || throw(ArgumentError("This continuation routine assumes R >= 0."))
    W = p.wB - p.c
    u_zero_revenue = clamp(logistic((W - p.wF) / p.s), 1e-10, 1 - 1e-10)
    zleft = logit(u_zero_revenue)
    zright = logit(1 - 1e-10)
    zgrid = range(zleft, zright; length = scan)
    residual(z) = branch_revenue(logistic(z), p, J) - R
    roots = Float64[]
    previous_z = zleft
    previous_value = residual(previous_z)
    if abs(previous_value) < 1e-11
        push!(roots, previous_z)
    end
    for z in zgrid[2:end]
        value = residual(z)
        if abs(value) < 1e-12
            push!(roots, z)
        elseif previous_value * value < 0
            push!(roots, scalar_bisection(residual, previous_z, z))
        end
        previous_z = z
        previous_value = value
    end
    unique_roots = Float64[]
    for root in sort(roots)
        if isempty(unique_roots) || abs(logistic(root) - logistic(unique_roots[end])) > 1e-8
            push!(unique_roots, root)
        end
    end
    equilibria = NamedTuple[]
    for z in unique_roots
        branch = equilibrium_from_u(logistic(z), p, J)
        x = [branch.F, branch.I]
        eigenvalues = eigvals(reduced_jacobian(x, p, J, R))
        residual_norm = norm(reduced_rhs(x, p, J, R), Inf)
        residual_norm < 1e-7 || continue
        min(branch.F, branch.I, branch.B) > 0 || continue
        push!(equilibria, (
            F = branch.F,
            I = branch.I,
            B = branch.B,
            eigenvalues = eigenvalues,
            stability = classify_eigenvalues(eigenvalues),
            residual = residual_norm,
            u = branch.u,
        ))
    end
    sort!(equilibria; by = e -> (e.F, e.I))
    return equilibria
end
function find_equilibria(p, J, R; tolerance = 1e-11)
    starts = Vector{Vector{Float64}}()
    for Ffraction in 0.025:0.05:0.925, Ifraction in 0.025:0.05:0.925
        if Ffraction + Ifraction < 0.975
            push!(starts, p.N .* [Ffraction, Ifraction])
        end
    end
    push!(starts, p.N .* [1 / 3, 1 / 3])
    equilibria = NamedTuple[]
    for start in starts
        x, converged, residual = newton_equilibrium(start, p, J, R; tolerance = tolerance)
        converged || continue
        F, I = x
        B = p.N - F - I
        if min(F, I, B) <= 0 || any(e -> norm([F - e.F, I - e.I], Inf) < 1e-6, equilibria)
            continue
        end
        eigenvalues = eigvals(reduced_jacobian(x, p, J, R))
        real_parts = real.(eigenvalues)
        stability_tolerance = 1e-7
        stability = if maximum(real_parts) < -stability_tolerance
            :stable
        elseif minimum(real_parts) > stability_tolerance
            :unstable
        else
            :saddle
        end
        push!(equilibria, (
            F = F,
            I = I,
            B = B,
            eigenvalues = eigenvalues,
            stability = stability,
            residual = residual,
        ))
    end
    sort!(equilibria; by = e -> (e.F, e.I))
    return equilibria
end
end
