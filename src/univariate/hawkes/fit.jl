"""
    StatsAPI.fit(::Type{HawkesProcess{T,MD}}, h::History; step_tol::Float64 = 1e-6, max_iter::Int = 1000, rng::AbstractRNG=default_rng()) where {T<:Real,MD<:PointProcessMarkDistribution}

Expectation-Maximization algorithm from [Lewis2011](@cite).
The relevant calculations are in page 4, equations 6-13.

Let (t₁ < ... < tₙ) be the event times over the interval [0, T). We use the immigrant-descendant representation,
where immigrants arrive at a constant base rate μ and each each arrival may generate descendants following the
activation function α exp(-ω(t - tᵢ)).

The algorithm consists in the following steps:
1. Start with some initial guess for the parameters μ, ψ, and ω. ψ = α ω is the branching factor.
2. Calculate λ(tᵢ; μ, ψ, ω) (`lambda_ts` in the code) using the procedure in [Ozaki1979](@cite).
3. For each tᵢ and each j < i, calculate Dᵢⱼ = P(tᵢ is a descendant of tⱼ) as

    Dᵢⱼ = ψ ω exp(-ω(tᵢ - tⱼ)) / λ(tᵢ; μ, ψ, ω).

    Define D = ∑_{j < i} Dᵢⱼ (expected number of descendants) and div = ∑_{j < i} (tᵢ - tⱼ) Dᵢⱼ. 
4. Update the parameters as
        μ = (N - D) / T
        ψ = D / N
        ω = D / div
5. If convergence criterion is met, return updated parameters, otherwise, back to step 2.

Notice that, in the implementation, the process is normalized so the average inter-event time is equal to 1 and, therefore, the interval of the process is transformed from T to N. Also, in equation (8) in the paper,

∑_{i=1:n} pᵢᵢ = ∑_{i=1:n} (1 - ∑_{j < i} Dᵢⱼ) = N - D.

"""
function StatsAPI.fit(
    ::Type{HawkesProcess{T,MD}},
    h::History;
    step_tol::Float64=1e-6,
    max_iter::Int=1000,
    rng::AbstractRNG=default_rng(),
) where {T<:Real,MD<:PointProcessMarkDistribution}
    mark_dist = fit(MD, h)

    n = nb_events(h)
    n == 0 && return HawkesProcess(zero(T), zero(T), zero(T), mark_dist)

    tmax = T(duration(h))
    # Normalize times so average inter-event time is 1 (T -> n)
    norm_ts = T.(h.times .* (n / tmax))

    # preallocate
    A = zeros(T, n)            # A[i] = sum_{j<i} exp(-ω (t_i - t_j))
    S = zeros(T, n)            # S[i] = sum_{j<i} (t_i - t_j) exp(-ω (t_i - t_j))
    lambda_ts = similar(A)     # λ_i

    # Λ(T) ≈ n after normalization
    # μ not too close to 0 or 1 so that both base and offspring contribute
    μ = T(0.2) + (T(0.6) * rand(rng, T))
    ψ = one(T) - μ                           # ψ = α/ω (branching ratio)
    t90 = T(0.5) + (T(1.5) * rand(rng, T))   # inverse of the time to decay to 10% in normalized time
    ω = log(T(10)) * t90

    n_iters = 0
    step = step_tol + one(T)

    # First event: A[1]=0, S[1]=0, so λ_1 = μ
    lambda_ts[1] = μ

    while (step >= step_tol) && (n_iters < max_iter)
        # compute A, S, and λ
        for i in 2:n
            Δ = norm_ts[i] - norm_ts[i - 1]
            e = exp(-ω * Δ)
            Ai_1 = A[i - 1]
            A[i] = e * (one(T) + Ai_1)
            S[i] = e * (S[i - 1] + Δ * (one(T) + Ai_1))
            lambda_ts[i] = μ + (ψ * ω) * A[i]
        end

        # E-step aggregates
        D = zero(T)   # expected number of descendants
        div = zero(T)   # ∑ (t_i - t_j) D_{ij}
        for i in 2:n
            w = (ψ * ω) / lambda_ts[i]  # factor common to all j<i
            D += w * A[i]
            div += w * S[i]
        end

        # Steps 4–5: M-step updates + convergence check
        new_μ = one(T) - (D / n)
        new_ψ = D / n
        new_ω = D / (div + eps(T))   # small guard to avoid div=0

        step = max(abs(μ - new_μ), abs(ψ - new_ψ), abs(ω - new_ω))
        μ, ψ, ω = new_μ, new_ψ, new_ω
        n_iters += 1

        # Prepare for next loop: reset λ₁ since A[1]=0 regardless of params
        lambda_ts[1] = μ
    end

    n_iters >= max_iter && @warn "Maximum number of iterations reached without convergence."

    # Unnormalize back to original time scale (T -> tmax):
    # parameters in normalized space (') relate to original by μ0=μ'*(n/tmax), ω0=ω'*(n/tmax), α0=(ψ'ω')*(n/tmax)
    return HawkesProcess(μ * (n / tmax), ψ * ω * (n / tmax), ω * (n / tmax), mark_dist)
end

# Bare type: floating-point parameters and no marks (marked histories must give the mark type).
function StatsAPI.fit(::Type{HawkesProcess}, h::History; kwargs...)
    return fit(HawkesProcess{default_param_type(h),default_mark_type(h)}, h; kwargs...)
end
