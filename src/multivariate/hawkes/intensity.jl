"""
    ground_intensity(pp::MultivariateHawkesProcess, t, h::History, d::Int)

Compute the ground intensity for dimension `d` of the multivariate Hawkes process `pp`
at time `t` given history `h`.

The ground intensity for dimension `d` is given by:
```
λ_d^g(t) = μ_d + Σ_{l=1..M} Σ_{tᵢˡ < t} α_{d,l} * exp(-ω_d * (t - tᵢˡ))
```
where:
- μ_d is the baseline intensity for dimension d
- α_{d,l} is the excitation coefficient from dimension l to dimension d
- ω_d is the decay rate for dimension d
- tᵢˡ are the event times in dimension l that occurred before time t

# Arguments
- `pp`: The multivariate Hawkes process
- `t`: Time at which to compute the intensity
- `h`: History of events up to time t
- `d`: Dimension for which to compute the intensity

# Returns
- The ground intensity λ_d^g(t) as a floating-point number
"""
function ground_intensity(
    pp::MultivariateHawkesProcess{T}, t, h::History, d::Int
) where {T<:Real}
    U = float(T)
    # Check if t is outside history
    (t < h.tmin || t > h.tmax) && return zero(U)

    # Baseline intensity for dimension d
    λ = U(pp.μ[d])

    # Find index of first event at or after t
    t_idx = searchsortedfirst(h.times, t)

    # Sum over all past events across all dimensions
    for i in 1:(t_idx - 1)
        l = h.dims[i]
        # Only add excitation if the past event has a valid dimension
        if !isnothing(l)
            α_dl = pp.α[d, l]
            α_dl == 0 && continue
            λ += U(α_dl) * exp(-U(pp.ω[d]) * (t - h.times[i]))
        end
    end

    return λ
end

"""
    ground_intensity_bound(pp::MultivariateHawkesProcess, t, h::History, d::Int)

Compute an upper bound on the ground intensity for dimension `d` of the multivariate
Hawkes process `pp` at time `t` given history `h`.

This is used by simulation algorithms (e.g., Ogata's thinning) to efficiently
sample candidate event times.

# Arguments
- `pp`: The multivariate Hawkes process
- `t`: Time at which to compute the bound
- `h`: History of events up to time t
- `d`: Dimension for which to compute the bound

# Returns
- A tuple `(B, L)` where:
  - `B` is an upper bound on the ground intensity for times in `[t, t+L)`
  - `L` is the length of the interval for which the bound is valid

# Implementation
The bound is computed as:
```
B = μ_d + Σ_{l=1..M} α_{d,l} * N_l(t)
```
where N_l(t) is the number of events in dimension l that occurred before time t.
This is a conservative bound since exp(-ω * (t - t_prev)) ≤ 1.
"""
function ground_intensity_bound(
    pp::MultivariateHawkesProcess{T}, t, h::History, d::Int
) where {T<:Real}
    U = float(T)
    # Compute upper bound on ground intensity for dimension d
    # The maximum possible intensity is when all past events contribute maximally
    # Since exp(-ω * (t - t_prev)) <= 1 for t >= t_prev
    # The maximum contribution from past events is sum of α[d, l] * N_l(t) for all l
    # where N_l(t) is the number of events in dimension l before time t

    # Count past events in each dimension
    M = ndims(pp)
    past_counts = zeros(Int, M)
    for l in 1:M
        past_counts[l] = nb_events(h, h.tmin, t, l)
    end

    # Maximum intensity: μ[d] + sum_l (α[d, l] * past_counts[l])
    max_intensity = U(pp.μ[d] + sum(pp.α[d, l] * past_counts[l] for l in 1:M))

    # For exponential decay kernels, the intensity can only decrease between events
    # So we can use the bound over the entire interval [t, tmax]
    # However, new events can increase the intensity, so we need to be careful
    # For Ogata's algorithm, we use a conservative interval length
    L = U(0.1)  # Use a small interval for better efficiency

    return (max_intensity, L)
end

"""
    integrated_ground_intensity(pp::MultivariateHawkesProcess, h::History, a, b, d::Int)

Compute the integrated ground intensity (compensator) for dimension `d` of the
multivariate Hawkes process `pp` over the interval `[a, b)` given history `h`.

The integrated ground intensity is:
```
Λ_d(a, b) = ∫_a^b λ_d^g(t) dt
```

For exponential decay kernels, this can be computed analytically:
```
Λ_d(a, b) = μ_d * (b - a) + Σ_{l=1..M} Σ_{tᵢˡ ∈ [a,b)} (α_{d,l} / ω_d) * 
            (exp(-ω_d * max(a - tᵢˡ, 0)) - exp(-ω_d * (b - tᵢˡ)))
```

# Arguments
- `pp`: The multivariate Hawkes process
- `h`: History of events
- `a`: Start of the integration interval
- `b`: End of the integration interval
- `d`: Dimension for which to compute the integral

# Returns
- The integrated ground intensity as a floating-point number
"""
function integrated_ground_intensity(
    pp::MultivariateHawkesProcess{T}, h::History, a, b, d::Int
) where {T<:Real}
    U = float(T)
    # If the interval is empty or outside history, return 0
    (a >= b || b <= h.tmin || a >= h.tmax) && return zero(U)

    # Adjust a to be at least h.tmin
    a_eff = max(a, h.tmin)
    b_eff = min(b, h.tmax)
    (a_eff >= b_eff) && return zero(U)

    # Baseline contribution
    Λ = U(pp.μ[d] * (b_eff - a_eff))

    ω_d = U(pp.ω[d])

    # Find indices of events in [h.tmin, b_eff)
    b_idx = searchsortedfirst(h.times, b_eff)

    # For each past event before b_eff, compute its contribution to the integral
    for i in 1:(b_idx - 1)
        t_i = h.times[i]
        l = h.dims[i]
        !isnothing(l) || continue

        α_dl = U(pp.α[d, l])
        α_dl == 0 && continue

        # The event contributes from max(t_i, a_eff) to b_eff
        t_start = max(t_i, a_eff)
        t_start >= b_eff && continue

        # Integral of α_dl * exp(-ω_d * (t - t_i)) from t_start to b_eff
        # = (α_dl / ω_d) * (exp(-ω_d * (t_start - t_i)) - exp(-ω_d * (b_eff - t_i)))
        Λ += (α_dl / ω_d) * (exp(-ω_d * (t_start - t_i)) - exp(-ω_d * (b_eff - t_i)))
    end

    return Λ
end

"""
    DensityInterface.logdensityof(pp::MultivariateHawkesProcess, h::History)

Compute the log-likelihood of history `h` given the multivariate Hawkes process `pp`.

The log-likelihood is computed as:
```
log p(h | pp) = Σ_{i=1..N} log λ_{d_i}(t_i, m_i) - Σ_{d=1..M} Λ_d(h.tmin, h.tmax)
```
where:
- N is the total number of events
- λ_{d_i}(t_i, m_i) is the intensity for event i (dimension d_i, time t_i, mark m_i)
- Λ_d(a, b) is the integrated ground intensity for dimension d over [a, b)

The intensity for an event with dimension d, time t, and mark m is:
```
λ_d(t, m) = λ_d^g(t) * densityof(mark_dist[d], t, h, m)
```

# Arguments
- `pp`: The multivariate Hawkes process
- `h`: History of events

# Returns
- The log-likelihood as a floating-point number
"""
function DensityInterface.logdensityof(
    pp::MultivariateHawkesProcess{T}, h::History
) where {T<:Real}
    U = float(T)
    M = ndims(pp)

    # If history is empty, return log of probability of no events
    if nb_events(h) == 0
        Λ_total = zero(U)
        for d in 1:M
            Λ_total += pp.μ[d] * duration(h)
        end
        return -Λ_total
    end

    # Compute log likelihood
    log_lik = zero(U)

    # For each event, add log of intensity at that time
    for i in eachindex(h.times)
        t_i = h.times[i]
        d_i = h.dims[i]
        m_i = h.marks[i]

        !isnothing(d_i) || continue  # Skip if dimension is not set

        # Ground intensity at time t_i for dimension d_i
        λ_ground = ground_intensity(pp, t_i, h, d_i)

        # Mark density for mark m_i in dimension d_i
        mark_dens = densityof(pp.mark_dist[d_i], t_i, History(h, d_i), m_i)

        λ_full = λ_ground * mark_dens

        # Avoid log(0)
        if λ_full <= 0
            return -U(Inf)
        end
        log_lik += log(λ_full)
    end

    # Subtract integrated ground intensity over the entire interval
    for d in 1:M
        Λ_d = integrated_ground_intensity(pp, h, h.tmin, h.tmax, d)
        log_lik -= Λ_d
    end

    return log_lik
end
