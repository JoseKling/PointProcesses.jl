function simulate(rng::AbstractRNG, pp::PoissonProcess, tmin::T, tmax::T) where {T<:Real}
    N = ndims(pp)
    h = History(
        tmin, tmax, promote_type([eltype(pp.mark_dists[d]) for d in 1:ndims(pp)]...), N
    )
    inter_dists = [Exponential(inv(pp.λ[d])) for d in 1:N]
    ts = [tmin + T(rand(rng, inter_dists[d])) for d in 1:N]
    ms = [sample_mark(rng, pp, ts[d], d, h) for d in 1:N]
    while any(ts .< tmax)
        ind_min = findmin(ts)[2]
        push!(h, ts[ind_min], ms[ind_min]; check_args=false)
        ts[ind_min] += rand(rng, inter_dists[ind_min])
        ms[ind_min] = sample_mark(rng, pp, ts[ind_min], ind_min, h)
    end
    return h
end
