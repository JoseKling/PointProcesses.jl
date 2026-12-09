#=
    simulate_poisson_times(rng, λ, tmin, tmax)

Simulate the event times of a homogeneous Poisson process with parameter λ on the interval [tmin, tmax).
Internal function to use in all other simulation algorithms.
=#
function simulate_poisson_times(rng::AbstractRNG, λ, tmin, tmax)
    N = rand(rng, Poisson(λ * (tmax - tmin)))
    times = [rand(rng, Uniform(tmin, tmax)) for _ in 1:N] # rand(rng, Uniform(tmin, tmax), N) always outputs a `Float64`
    sort!(times)
    return times
end

# Validate [tmin, tmax) and promote its bounds to a common float type
function float_bounds(tmin::Real, tmax::Real)
    if !(isfinite(tmin) && isfinite(tmax) && tmin < tmax)
        throw(
            DomainError(
                (tmin, tmax),
                "The simulation interval [tmin, tmax) must be finite with tmin < tmax.",
            ),
        )
    end
    return float.(promote(tmin, tmax))
end

"""
    simulate_ogata(rng, pp, tmin, tmax)

Simulate a temporal point process `pp` on interval `[tmin, tmax)` using Ogata's algorithm.
"""
function simulate_ogata(
    rng::AbstractRNG, pp::AbstractUnivariateProcess, tmin::Real, tmax::Real
)
    a, b = float_bounds(tmin, tmax)
    T = typeof(a)
    M = eltype(pp.mark_dist)
    h = History(a, b, M)
    t = a
    while t < b
        B, L = ground_intensity_bound(pp, t + eps(t), h)
        τ = B > 0 ? T(rand(rng, Exponential(inv(B)))) : typemax(inv(B))
        if τ > L
            t = t + L
        elseif τ <= L
            U_max = ground_intensity(pp, t + τ, h) / B
            U = rand(rng, typeof(U_max))
            if U < U_max
                if t + τ < b
                    m = sample_mark(rng, pp, t + τ, h)
                    push!(h, t + τ, m; check_args=false)
                end
            end
            t = t + τ
        end
    end
    return h
end

function simulate(rng::AbstractRNG, pp::AbstractUnivariateProcess, args...; kwargs...)
    return simulate_ogata(rng, pp, args...; kwargs...)
end

function simulate(pp::AbstractPointProcess, args...; kwargs...)
    return simulate(default_rng(), pp, args...; kwargs...)
end
