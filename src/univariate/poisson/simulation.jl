function simulate(rng::AbstractRNG, pp::PoissonProcess, tmin::Real, tmax::Real)
    a, b = float_bounds(tmin, tmax)
    T = typeof(a)
    h = History(a, b, eltype(pp.mark_dist))
    inter_dist = Exponential(inv(pp.λ))
    t = a + T(rand(rng, inter_dist))
    while t < b
        m = sample_mark(rng, pp, t, h)
        push!(h, t, m; check_args=false)
        t += T(rand(rng, inter_dist))
    end
    return h
end
