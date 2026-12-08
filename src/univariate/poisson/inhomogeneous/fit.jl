"""
Fitting methods for inhomogeneous Poisson processes with various intensity functions.

For parametric intensity functions (PolynomialIntensity, ExponentialIntensity, etc.),
we use maximum likelihood estimation. The log-likelihood is:

    ℓ = ∑ᵢ log(λ(tᵢ)) - ∫ₐᵇ λ(t) dt

For most parametric forms, we use numerical optimization with automatic differentiation.
"""

## Generic MLE infrastructure

#=
    negative_loglikelihood_ipp(params, intensity_type, times, tmin, tmax, integration_config; kwargs...)

Compute the negative log-likelihood for an inhomogeneous Poisson process.

This is the objective function to minimize during MLE. It uses the general form:
    -ℓ(θ) = -∑ᵢ log(λ(tᵢ; θ)) + ∫ₐᵇ λ(t; θ) dt

# Arguments
- `h`: the event history
- `f`: A ParametricIntensity intensity function (e.g., ExponentialIntensity{Float64})
- keyword `integration_config`: IntegrationConfig for numerical integration

# Returns
Negative log-likelihood value (to be minimized).
=#
function negative_loglikelihood_ipp(
    h::History, f::ParametricIntensity; integration_config=IntegrationConfig()
)
    # Check for invalid intensities at event times and sum log intensities
    log_sum = zero(eltype(h.times))
    for t in h.times
        λ = f(t)
        if !(λ > 0) || !isfinite(λ)
            return Inf
        end
        log_sum += log(λ)
        if !isfinite(log_sum)
            return Inf
        end
    end

    # Compute integrated intensity
    Λ = integrated_intensity(f, h.tmin, h.tmax, integration_config)

    # Check if integrated intensity is valid
    if Λ < 0 || !isfinite(Λ)
        return Inf  # Invalid parameters
    end

    # Return negative log-likelihood
    return Λ - log_sum
end

function StatsAPI.fit(F::Type{<:ParametricIntensity}, h::History, init_params; kwargs...)
    return fit(F, [h], init_params; kwargs...)
end

function StatsAPI.fit(
    F::Type{<:ParametricIntensity},
    hs::AbstractVector{<:History},
    init_params;
    optimizer=LBFGS(),
    autodiff=:forward,
    integration_config=IntegrationConfig(),
    intensity_kwargs...,
)

    # Independent histories: negative log-likelihoods add up
    function objective(params)
        f = from_params(F, params; intensity_kwargs...)
        return sum(
            h -> negative_loglikelihood_ipp(h, f; integration_config=integration_config), hs
        )
    end

    result = optimize(objective, init_params, optimizer; autodiff=autodiff)

    # Extract optimal parameters
    optimal_params = Optim.minimizer(result)

    return from_params(F, optimal_params; intensity_kwargs...)
end

function StatsAPI.fit(
    ::Type{<:InhomogeneousPoissonProcess{F,D}},
    h::History,
    init_params;
    integration_config=IntegrationConfig(),
    kwargs...,
) where {F<:ParametricIntensity,D}
    # Fit mark distribution independently
    mark_dist = fit(D, h)

    intensity = fit(F, h, init_params; integration_config=integration_config, kwargs...)
    return InhomogeneousPoissonProcess(intensity, mark_dist)
end

# All events as one history, so that mark distributions are fitted on a `History` as in the
# single-history methods. Trials can overlap, so times may repeat: skip the checks.
function pooled_history(hs::AbstractVector{<:History})
    times = mapreduce(event_times, vcat, hs)
    marks = mapreduce(event_marks, vcat, hs)
    perm = sortperm(times)
    tmin, tmax = minimum(min_time, hs), maximum(max_time, hs)
    return History(times[perm], tmin, tmax, marks[perm]; check_args=false)
end

function StatsAPI.fit(
    ::Type{<:InhomogeneousPoissonProcess{F,D}},
    hs::AbstractVector{<:History},
    init_params;
    integration_config=IntegrationConfig(),
    kwargs...,
) where {F<:ParametricIntensity,D}
    # Fit mark distribution independently
    mark_dist = fit(D, pooled_history(hs))

    intensity = fit(F, hs, init_params; integration_config=integration_config, kwargs...)
    return InhomogeneousPoissonProcess(intensity, mark_dist)
end

## Piecewise constant intensity (closed-form MLE)

# MLE per bin: event count / observed time, over all histories (0 if never observed)
function piecewise_constant_rates(
    ::Type{R}, hs::AbstractVector{<:History}, breakpoints::AbstractVector
) where {R}
    n_bins = length(breakpoints) - 1
    rates = Vector{R}(undef, n_bins)
    for i in 1:n_bins
        a, b = breakpoints[i], breakpoints[i + 1]
        count = sum(h -> nb_events(h, a, b), hs)
        exposure = sum(h -> max(min(b, max_time(h)) - max(a, min_time(h)), 0), hs)
        rates[i] = exposure > 0 ? count / exposure : zero(R)
    end
    return rates
end

function StatsAPI.fit(
    ::Type{<:InhomogeneousPoissonProcess{PiecewiseConstantIntensity{R},D}},
    h::History,
    breakpoints::Vector;
    kwargs...,
) where {R,D}
    mark_dist = fit(D, h)
    rates = piecewise_constant_rates(R, [h], breakpoints)
    intensity = PiecewiseConstantIntensity(breakpoints, rates)
    return InhomogeneousPoissonProcess(intensity, mark_dist)
end

function StatsAPI.fit(
    ::Type{<:InhomogeneousPoissonProcess{PiecewiseConstantIntensity{R},D}},
    hs::AbstractVector{<:History},
    breakpoints::Vector;
    kwargs...,
) where {R,D}
    mark_dist = fit(D, pooled_history(hs))
    rates = piecewise_constant_rates(R, hs, breakpoints)
    intensity = PiecewiseConstantIntensity(breakpoints, rates)
    return InhomogeneousPoissonProcess(intensity, mark_dist)
end

function StatsAPI.fit(
    pptype::Type{<:InhomogeneousPoissonProcess{PiecewiseConstantIntensity{R},D}},
    h::Union{History,AbstractVector{<:History}},
    n_bins::Int;
    kwargs...,
) where {R,D}
    # Equal-width bins over all observation windows
    hs = h isa History ? [h] : h
    tmin = minimum(min_time, hs)
    tmax = maximum(max_time, hs)
    breakpoints = collect(range(tmin, tmax; length=n_bins + 1))
    return fit(pptype, h, breakpoints; kwargs...)
end
