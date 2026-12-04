"""
    time_change(h::History, pp::MultivariateHawkesProcess)

Time rescaling for multivariate Hawkes processes. Specialized single-pass version of the
generic `time_change(h, pp)`, following the Ozaki (1979) recursion: each dimension `d` is
transformed by its own compensator `Λ_d`, so by the time-rescaling theorem the rescaled
process in dimension `d` is a unit-rate Poisson process. The durations of the rescaled
processes may differ across dimensions: the m-th rescaled process is defined on
the interval `[0, Λ_m(pp, h, h.tmin, h.tmax))`.

The output is a single `History` containing the rescaled event times of all dimensions.
"""
function time_change(h::History{R}, pp::MultivariateHawkesProcess) where {R<:Real}
    ndims(h) == ndims(pp) || throw(
        DimensionMismatch(
            "The history has $(ndims(h)) dimensions but the process has $(ndims(pp))."
        ),
    )
    T = float(R)
    M = ndims(pp)
    μ = T.(pp.μ)
    ω = T.(pp.ω)
    α = T.(pp.α)

    # Accumulators for the compensators Λ_d(t) = μ_d (t - h.tmin) + (sum_α[d] - A[d]) / ω_d
    A = zeros(T, M)
    sum_α = zeros(T, M)
    vec_times = [T[] for _ in 1:M]
    t_prev = T(h.tmin)
    for i in eachindex(h.times)
        t_i = T(h.times[i])
        d_i = h.dims[i]
        A .*= exp.(-ω .* (t_i - t_prev))  # decay of past activations over the last interval
        # Diagnostic transform of event i: Λ_{d_i}(t_i) excludes the event's own jump
        push!(vec_times[d_i], μ[d_i] * (t_i - h.tmin) + inv(ω[d_i]) * (sum_α[d_i] - A[d_i]))
        # Add the activation jumps triggered by event i in every dimension
        sum_α .+= α[:, d_i]
        A .+= α[:, d_i]
        t_prev = t_i
    end
    # Remaining activation decays until the end of the observation window
    A .*= exp.(-ω .* (T(h.tmax) - t_prev))
    vec_tmax = μ .* (T(h.tmax) - T(h.tmin)) .+ inv.(ω) .* (sum_α .- A)
    vec_marks = [collect(event_marks(h, d)) for d in 1:M]
    # Flatten with explicit dimensions: the vec-of-vec History constructor would set
    # dims = nothing when M == 1, losing the dimension structure
    flat_times = reduce(vcat, vec_times)
    flat_marks = reduce(vcat, vec_marks)
    flat_dims = reduce(vcat, [fill(d, length(vec_times[d])) for d in 1:M])
    perm = sortperm(flat_times)
    return History(
        flat_times[perm], zero(T), maximum(vec_tmax), flat_marks[perm], flat_dims[perm], M
    )
end
