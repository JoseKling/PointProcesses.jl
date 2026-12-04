"""
    StatsAPI.fit(::Type{MultivariateHawkesProcess{T}}, h::History; kwargs...)

EM algorithm for estimating parameters of a multivariate Hawkes process.

This extends the EM algorithm from [Lewis2011](@cite) for multivariate processes.
For each dimension m, the algorithm treats events as immigrants (rate μₘ) or descendants
of events in dimension l. We optimize over ψₘₗ = αₘₗ / ωₘ (branching ratio) rather than α directly,
following the univariate implementation.

The mark distribution of each dimension is fitted from the events in that dimension
(`fit(MD, History(h, m))`), mirroring the univariate case. By default no marks are
assumed (`mark_dist_type = NoMarks`); pass a distribution type (e.g. `Categorical`) to
fit one from the marks of each dimension, or a vector with one type per dimension.

# Arguments
- `h`: History of the process to fit.
- `step_tol`: Convergence tolerance on parameter updates.
- `max_iter`: Maximum number of EM iterations.
- `rng`: Random number generator used for the initial guesses.
- `mark_dist_type`: Mark distribution type shared by all dimensions, or one type per
  dimension. Defaults to `NoMarks`.

# References
- Lewis, T., & Mohler, G. (2011). Nonparametric Estimation of Multivariate Hawkes Processes.
  Journal of Time Series Analysis, 32(5), 548-564.
  [DOI:10.1111/j.1467-9892.2011.00735.x](https://doi.org/10.1111/j.1467-9892.2011.00735.x)
"""
function StatsAPI.fit(
    ::Type{MultivariateHawkesProcess{T}},
    h::History;
    step_tol::Float64=1e-6,
    max_iter::Int=1000,
    rng::AbstractRNG=default_rng(),
    mark_dist_type::Union{Type,AbstractVector{<:Type}}=NoMarks,
) where {T<:Real}
    # Number of dimensions
    D = ndims(h)

    # Each dimension's mark distribution is fitted from the events in that dimension
    if mark_dist_type isa AbstractVector
        length(mark_dist_type) == D || throw(
            DimensionMismatch("`mark_dist_type` must have one entry per dimension ($D)."),
        )
        mark_dist = [fit(MD, History(h, d)) for (d, MD) in enumerate(mark_dist_type)]
    else
        mark_dist = [fit(mark_dist_type, History(h, d)) for d in 1:D]
    end

    # If no events, return zero process
    n = nb_events(h)
    n == 0 && return MultivariateHawkesProcess(
        zeros(T, D), zeros(T, D, D), zeros(T, D), mark_dist
    )

    tmax = T(duration(h))

    # Normalize time: scale so average inter-event time is ~1. For numerical stability.
    # The normalized observation interval then has length n, as in the univariate case.
    norm_factor = n / tmax

    N_d = [count(==(d), h.dims) for d in 1:D]

    # Running Ozaki recursion state. Only the values for the current event are needed:
    # A_cur[m, l] = activation at the current event for dimension m from dimension l
    # S_cur[m, l] = time-weighted activation at the current event for m from l
    A_cur = zeros(T, D, D)
    S_cur = zeros(T, D, D)

    # M-step accumulators
    # total_Desc_per_pair[m, l] = Σ_{i: d_i = m} A[m, l][i] / λ_m(t_i)
    #   = expected number of descendants in dimension m with parents in dimension l
    # total_div[m] = Σ_{i: d_i = m} S[m, l][i] / λ_m(t_i), summed over parents l
    #   = expected ∑ (t_i - t_j) D_{i,j} over all descendants in dimension m
    total_Desc_per_pair = zeros(T, D, D)
    total_div = zeros(T, D)

    # Initial guesses. Normalized
    μ = T(0.1) .+ T(0.8) .* rand(rng, T, D)
    ψ = T(0.1) .* rand(rng, T, D, D)  # Branching ratio
    ω = T(0.5) .+ T(1.5) .* rand(rng, T, D)

    step = step_tol + one(T)
    n_iters = 0

    while (step >= step_tol) && (n_iters < max_iter)
        fill!(A_cur, zero(T))
        fill!(S_cur, zero(T))
        fill!(total_Desc_per_pair, zero(T))
        fill!(total_div, zero(T))

        # === E-step: single pass over events, fusing the Ozaki recursion with the
        # M-step accumulation. λ_i is only known once the whole row m = m_i has been
        # updated, so the contributions of event i are accumulated in a second,
        # cheap pass over l after the recursion update. ===
        for i in 1:n
            m_i = h.dims[i]
            λ = μ[m_i]  # Constant baseline

            if i > 1
                Δ = T((h.times[i] - h.times[i - 1]) * norm_factor)
                m_prev = h.dims[i - 1]

                for m in 1:D
                    # Decay depends only on the target dimension m, so compute once per m
                    e = exp(-ω[m] * Δ)
                    for l in 1:D
                        # Activation from dimension l to dimension m at event i
                        # If previous event was in dimension l, it contributes ψ[m,l] * ω[m]
                        a_old = A_cur[m, l]
                        prev_contrib = (m_prev == l) ? ψ[m, l] * ω[m] : zero(T)
                        A_cur[m, l] = e * (prev_contrib + a_old)
                        S_cur[m, l] = e * (S_cur[m, l] + Δ * (prev_contrib + a_old))
                    end
                end
                # All excitation received by dimension m_i decays at rate ω[m_i],
                # so the intensity of event i is the baseline plus the row m_i
                λ += sum(@view A_cur[m_i, :])
            end

            # Event i contributes A[m_i, l][i] / λ_i and S[m_i, l][i] / λ_i to the
            # M-step aggregates; A_cur and S_cur now hold exactly those values
            if λ > eps(T)
                invλ = inv(λ)
                total_div[m_i] += sum(@view S_cur[m_i, :]) * invλ
                for l in 1:D
                    total_Desc_per_pair[m_i, l] += A_cur[m_i, l] * invλ
                end
            end
        end

        # === M-step: Update parameters ===
        new_μ = copy(μ)
        new_ψ = copy(ψ)
        new_ω = copy(ω)

        for m in 1:D
            # μ[m] = (N_m - descendants in m) / T, in normalized time where T = n.
            # Descendants in dimension m have parents in any dimension l.
            # ω[m] = total descendants in m / their time-weighted sum.
            # Both quantities sum total_Desc_per_pair[m, l] over the parents l.
            descendants_in_m = sum(@view total_Desc_per_pair[m, :])
            new_μ[m] = max(eps(T), (N_d[m] - descendants_in_m) / (tmax * norm_factor))
            if total_div[m] > eps(T)
                new_ω[m] = max(eps(T), descendants_in_m / total_div[m])
            end
        end

        for m in 1:D, l in 1:D
            # ψ[m,l] = expected offspring in m per event in l
            if N_d[l] > 0
                new_ψ[m, l] = max(eps(T), total_Desc_per_pair[m, l] / N_d[l])
            end
        end

        # Check convergence
        step = max(
            maximum(abs.(μ - new_μ)), maximum(abs.(ψ - new_ψ)), maximum(abs.(ω - new_ω))
        )

        μ, ψ, ω = new_μ, new_ψ, new_ω
        n_iters += 1
    end

    n_iters >= max_iter &&
        @warn "Maximum iterations reached without convergence in fit(MultivariateHawkesProcess)."

    # Unnormalize parameters back to original time scale
    # Following the univariate implementation:
    # μ_orig = μ_norm * (N_total / tmax)
    # α_orig = ψ_norm * ω_norm * (N_total / tmax)
    # ω_orig = ω_norm * (N_total / tmax)
    μ_orig = μ .* norm_factor
    α_orig = [ψ[m, l] * ω[m] * norm_factor for m in 1:D, l in 1:D]
    ω_orig = ω .* norm_factor

    return MultivariateHawkesProcess(μ_orig, α_orig, ω_orig, mark_dist)
end
