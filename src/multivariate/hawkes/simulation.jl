"""
    simulate([rng,] pp::MultivariateHawkesProcess, tmin, tmax)

Simulate a realization of the multivariate Hawkes process `pp` on the interval `[tmin, tmax)`.

This uses the Poisson cluster (branching) representation of the Hawkes process, like the
univariate simulation. Base events ("immigrants") arrive as independent homogeneous
Poisson processes with rates `pp.μ[d]`. Each event in dimension `l` at time `t_p`
triggers in dimension `d` an inhomogeneous Poisson process with rate
`pp.α[d, l] * exp(-pp.ω[d] * (t - t_p))` on `[t_p, tmax)`, which is simulated exactly
with the inverse transform method exploiting the closed-form integral of the exponential
kernel. The dimension of each event is therefore drawn as part of the branching
structure, and marks are sampled from the mark distribution of the event's dimension.

# Arguments
- `rng`: Random number generator (optional, defaults to `default_rng()`)
- `pp`: The multivariate Hawkes process
- `tmin`: Start of the simulation interval
- `tmax`: End of the simulation interval

# Returns
- A `History` object containing the simulated events

# Implementation Notes
- First generation: immigrants sampled per dimension with rate `μ_d`
- Later generations: for each parent, descendants in each dimension are generated with
  the inverse transform method (exact for exponential kernels, no thinning or rejection)
- Events are finally sorted by time and marks are sampled per event from
  `pp.mark_dist[d]`
- The loop terminates only for stable (subcritical) parameters, i.e. when the spectral
  radius of the matrix with entries `α[d, l] / ω[d]` is strictly below one. Near-critical
  processes may take very long to simulate.
"""
function simulate(
    rng::AbstractRNG, pp::MultivariateHawkesProcess{T}, tmin::Real, tmax::Real
) where {T<:Real}
    U = float(T)
    M = ndims(pp)

    # Generation 0: immigrants, independent homogeneous Poisson processes with rates μ_d
    times = U[]
    dims = Int[]
    for d in 1:M
        immigrant_times = simulate_poisson_times(rng, U(pp.μ[d]), U(tmin), U(tmax))
        append!(times, immigrant_times)
        append!(dims, fill(d, length(immigrant_times)))
    end

    # Later generations: descendants triggered by each parent event
    generate_descendants!(rng, times, dims, pp, U(tmax))
    perm = sortperm(times)
    times = times[perm]
    dims = dims[perm]

    # Sample the marks once all times and dimensions are known, then build the history
    # with one vector of times and marks per dimension
    h_temp = History(times, U(tmin), U(tmax), Nothing[], dims, M; check_args=false)
    marktype = promote_type([eltype(md) for md in pp.mark_dist]...)
    vec_times = [U[] for _ in 1:M]
    vec_marks = [marktype[] for _ in 1:M]
    for i in eachindex(times)
        d = dims[i]
        push!(vec_times[d], times[i])
        push!(vec_marks[d], sample_mark(rng, pp, times[i], h_temp, d))
    end

    return History(vec_times, U(tmin), U(tmax), vec_marks; check_args=false)
end

function one_parent!(
    rng::AbstractRNG,
    times::Vector{T},
    dims::Vector{Int},
    mh::MultivariateHawkesProcess,
    parent_t::T,
    parent_m::Int,
    tmax::Real,
) where {T<:Real}
    for m in 1:ndims(mh)
        α = mh.α[m, parent_m] # excitation from dimension parent_m to dimension m
        α == 0 && continue
        sim_transf = descendants(rng, parent_t, α, mh.ω[m], tmax)
        append!(times, sim_transf)
        append!(dims, fill(m, length(sim_transf)))
    end
    return nothing
end
