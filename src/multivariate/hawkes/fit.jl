"""
    StatsAPI.fit(::Type{MultivariateHawkesProcess{T}}, h::History; kwargs...)

EM algorithm for estimating parameters of a multivariate Hawkes process.

This extends the EM algorithm from [Lewis2011](@cite) for multivariate processes.
For each dimension m, the algorithm treats events as immigrants (rate μₘ) or descendants
of events in dimension l. We optimize over ψₘₗ = αₘₗ / ωₗ (branching ratio) rather than α directly,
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
    M = ndims(h)
    
    # Each dimension's mark distribution is fitted from the events in that dimension,
    # mirroring the univariate `mark_dist = fit(MD, h)`. A single type is shared by all
    # dimensions, or one type per dimension can be passed as a vector.
    if mark_dist_type isa AbstractVector
        length(mark_dist_type) == M ||
            throw(DimensionMismatch("`mark_dist_type` must have one entry per dimension ($(M))."))
        mark_dist = [fit(MD, History(h, d)) for (d, MD) in enumerate(mark_dist_type)]
    else
        mark_dist = [fit(mark_dist_type, History(h, d)) for d in 1:M]
    end
    
    # If no events, return zero process
    if nb_events(h) == 0
        return MultivariateHawkesProcess(
            zeros(T, M), zeros(T, M, M), zeros(T, M), mark_dist
        )
    end
    
    # Total duration and number of events
    tmax = T(duration(h))
    N_total = nb_events(h)
    
    # Normalize time: scale so average inter-event time is ~1
    # This improves numerical stability (following univariate implementation)
    norm_factor = N_total / tmax
    norm_times = T.(h.times .* norm_factor)
    
    # Count events per dimension
    N_m = [count(==(m), h.dims) for m in 1:M]
    
    # Preallocate for Ozaki recursion
    n = nb_events(h)
    # A[m,l][i] = activation at event i for dimension m from dimension l
    A = [zeros(T, n) for _ in 1:M, _ in 1:M]
    # S[m,l][i] = time-weighted activation at event i for dimension m from dimension l
    S = [zeros(T, n) for _ in 1:M, _ in 1:M]
    lambda_ts = zeros(T, n)  # Intensity at each event time for its dimension
    
    # Initial parameter guesses (avoid extremes)
    # We optimize over (μ, ψ, ω) where ψ[m,l] = α[m,l] / ω[l]
    μ = T(0.1) .+ T(0.8) .* rand(rng, T, M)
    ψ = T(0.1) .* rand(rng, T, M, M)  # Branching ratio
    ω = T(0.5) .+ T(1.5) .* rand(rng, T, M)
    
    step = step_tol + one(T)
    n_iters = 0
    
    while (step >= step_tol) && (n_iters < max_iter)
        # === E-step: Compute A, S, and λ using Ozaki recursion ===
        fill!(lambda_ts, zero(T))
        
        for m in 1:M, l in 1:M
            fill!(A[m, l], zero(T))
            fill!(S[m, l], zero(T))
        end
        
        for i in 1:n
            m_i = h.dims[i]
            lambda_ts[i] = μ[m_i]  # Baseline
            
            if i == 1
                # First event: only baseline, no activation
                for m in 1:M, l in 1:M
                    A[m, l][1] = zero(T)
                    S[m, l][1] = zero(T)
                end
            else
                Δ = norm_times[i] - norm_times[i - 1]
                m_prev = h.dims[i - 1]
                
                for m in 1:M, l in 1:M
                    e = exp(-ω[l] * Δ)
                    # Activation from dimension l to dimension m at event i
                    # If previous event was in dimension l, it contributes ψ[m,l] * ω[l]
                    prev_contrib = (m_prev == l) ? ψ[m, l] * ω[l] : zero(T)
                    A[m, l][i] = e * (prev_contrib + A[m, l][i - 1])
                    S[m, l][i] = e * (S[m, l][i - 1] + Δ * (prev_contrib + A[m, l][i - 1]))
                    
                    # Add to intensity if we're computing for the current dimension
                    if m == m_i
                        lambda_ts[i] += A[m, l][i]
                    end
                end
            end
        end
        
        # === M-step: Update parameters ===
        new_μ = copy(μ)
        new_ψ = copy(ψ)
        new_ω = copy(ω)
        
        # Accumulators for M-step
        total_D = zeros(T, M)  # Total descendants per dimension
        total_D_per_pair = zeros(T, M, M)  # D[m,l] = Σ_i Σ_{j<i} D_{i,j}^{m,l}
        total_div = zeros(T, M)  # Time-weighted descendants per dimension
        
        # Compute D aggregates
        # D_{i,j}^{m,l} = [ψ[m,l] * ω[l] * exp(-ω[l] * (t_i - t_j))] / λ_m(t_i)
        # Using Ozaki: A[m,l][i] = Σ_{j<i, d_j=l} ψ[m,l] * ω[l] * exp(-ω[l] * (t_i - t_j))
        # So Σ_{j<i, d_j=l} D_{i,j}^{m,l} = A[m,l][i] / λ_m(t_i)
        # For ω[l], we need total_D[l] = Σ_{i,m} Σ_{j<i, d_j=l} D_{i,j}^{m,l}
        # and total_div[l] = Σ_{i,m} Σ_{j<i, d_j=l} (t_i - t_j) * D_{i,j}^{m,l}
        for i in 1:n
            m_i = h.dims[i]
            for l in 1:M
                if lambda_ts[i] > eps(T)
                    total_D_per_pair[m_i, l] += A[m_i, l][i] / lambda_ts[i]
                    # For ω[l], accumulate across all target dimensions
                    # Each event i in dimension m_i contributes A[m_i,l][i] / λ_m_i(t_i)
                    # to the total descendants from dimension l
                end
            end
        end
        
        # Recompute total_D and total_div for each source dimension l
        # total_D[l] = Σ_m Σ_i A[m,l][i] / λ_m(t_i) where i ranges over events in dimension m
        # total_div[l] = Σ_m Σ_i S[m,l][i] / λ_m(t_i) where i ranges over events in dimension m
        fill!(total_D, zero(T))
        fill!(total_div, zero(T))
        for l in 1:M
            for m in 1:M
                for i in 1:n
                    if h.dims[i] == m && lambda_ts[i] > eps(T)
                        total_D[l] += A[m, l][i] / lambda_ts[i]
                        total_div[l] += S[m, l][i] / lambda_ts[i]
                    end
                end
            end
        end
        
        # Update parameters
        for m in 1:M
            # μ[m] = (N_m - total_D[m]) / T in normalized time
            new_μ[m] = max(eps(T), (N_m[m] - total_D[m]) / (tmax * norm_factor))
        end
        
        for m in 1:M, l in 1:M
            # ψ[m,l] = total_D_per_pair[m,l] / N_m[l]
            if N_m[l] > 0
                new_ψ[m, l] = max(eps(T), total_D_per_pair[m, l] / N_m[l])
            end
        end
        
        for l in 1:M
            # ω[l] = total_D[l] / total_div[l]
            if total_div[l] > eps(T)
                new_ω[l] = max(eps(T), total_D[l] / total_div[l])
            end
        end
        
        # Check convergence
        step = max(
            maximum(abs.(μ - new_μ)),
            maximum(abs.(ψ - new_ψ)),
            maximum(abs.(ω - new_ω))
        )
        
        μ, ψ, ω = new_μ, new_ψ, new_ω
        n_iters += 1
    end
    
    n_iters >= max_iter && @warn "Maximum iterations reached without convergence in fit(MultivariateHawkesProcess)."
    
    # Unnormalize parameters back to original time scale
    # Following the univariate implementation:
    # μ_orig = μ_norm * (N_total / tmax)
    # α_orig = ψ_norm * ω_norm * (N_total / tmax)
    # ω_orig = ω_norm * (N_total / tmax)
    μ_orig = μ .* norm_factor
    α_orig = [ψ[m, l] * ω[l] * norm_factor for m in 1:M, l in 1:M]
    ω_orig = ω .* norm_factor
    
    return MultivariateHawkesProcess(μ_orig, α_orig, ω_orig, mark_dist)
end
