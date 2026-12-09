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

"""
    simulate_ogata(rng, pp, tmin, tmax)

Simulate a temporal point process `pp` on interval `[tmin, tmax)` using Ogata's algorithm.
"""
function simulate_ogata(
    rng::AbstractRNG, pp::AbstractUnivariateProcess, tmin::T, tmax::T
) where {T<:Real}
    M = eltype(pp.mark_dist)
    h = History(tmin, tmax, M)
    t = tmin
    while t < tmax
        B, L = ground_intensity_bound(pp, t + eps(t), h)
        τ = B > 0 ? T(rand(rng, Exponential(inv(B)))) : typemax(inv(B))
        if τ > L
            t = t + L
        elseif τ <= L
            U_max = ground_intensity(pp, t + τ, h) / B
            U = rand(rng, typeof(U_max))
            if U < U_max
                if t + τ < tmax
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

#=
    generate_descendants!(rng, times, dims, pp, tmax)

Shared driver for simulating Hawkes processes through their Poisson cluster
(branching) representation. The vectors `times` and `dims` contain the event times and
dimensions generated so far. Events with indices in `gen_start:gen_end` form the current
generation, gen_0 being the immigrants. For each parent in the current generation,
`one_parent!(rng, times, dims, pp, parent_t, parent_d, tmax)` appends its descendants
(the parameters of each branch may depend on the parent's dimension).
The loop stops when a generation produces no further events, which requires the
process to be stable (subcritical).
=#
function generate_descendants!(
    rng::AbstractRNG,
    times::Vector{T},
    dims::Vector{Int},
    pp::AbstractPointProcess,
    tmax::Real,
) where {T<:Real}
    gen_start = 1           # Starting index of the current generation
    gen_end = length(times) # Last index of the current generation
    while gen_start <= gen_end
        for parent_idx in gen_start:gen_end
            one_parent!(rng, times, dims, pp, times[parent_idx], dims[parent_idx], tmax)
        end
        # The next generation are the descendants of the current one
        gen_start = gen_end + 1
        gen_end = length(times)
    end
    return nothing
end

#=
    descendants(rng, parent, α, ω, tmax)

Generates the descendants of one single parent triggering an inhomogeneous Poisson
process with rate α exp(-ω(t - parent)) on [parent, tmax), using the inverse transform
method. Internal helper for Hawkes process simulation.
=#
function descendants(
    rng::AbstractRNG, parent::T, α::Real, ω::Real, tmax::Real
) where {T<:Real}
    U = float(T)
    αU = U(α)
    ωU = U(ω)
    activation_integral = (αU / ωU) * (one(U) - exp(ωU * (U(parent) - U(tmax))))
    sim_transf = simulate_poisson_times(rng, one(U), zero(U), activation_integral)
    @. sim_transf = U(parent) - (inv(ωU) * log(one(U) - ((ωU / αU) * sim_transf))) # Inverse of integral of the activation function
    return sim_transf
end
