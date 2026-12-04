function simulate(rng::AbstractRNG, hp::HawkesProcess, tmin, tmax)
    sim = simulate_poisson_times(rng, hp.μ, tmin, tmax) # Immigrants: base rate Poisson process
    dims = fill(1, length(sim))
    generate_descendants!(rng, sim, dims, hp, tmax) # Recursively generates descendants from first events
    perm = sortperm(sim)
    sim = sim[perm]
    h = History(eltype(sim)[], tmin, tmax, eltype(hp.mark_dist)[], Nothing[], 1)
    for event in sim
        push!(h, event, sample_mark(rng, hp, event, h))
    end
    return h
end

#=
Internal function for simulating Hawkes processes.
The first generation, gen_0, is the `immigrants`, which is a set of event times.
For each t_g ∈ gen_n, simulate an inhomogeneous Poisson process over the interval [t_g, T]
with intensity λ(t) = α exp(-ω(t - t_g)) with the inverse method.
gen_{n+1} is the set of all events simulated from all events in gen_n.
The algorithm stops when the simulation from one generation results in no further events.
=#
function one_parent!(
    rng::AbstractRNG,
    times::Vector{T},
    dims::Vector{Int},
    hp::HawkesProcess,
    parent_t::T,
    _,
    tmax::Real,
) where {T<:Real}
    sim_transf = descendants(rng, parent_t, hp.α, hp.ω, tmax)
    append!(times, sim_transf)
    append!(dims, fill(1, length(sim_transf)))
    return nothing
end
