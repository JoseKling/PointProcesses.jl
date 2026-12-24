"""
    History{T<:Real, M}

Linear event histories with temporal locations of type `T` and marks of type `M`.

# Fields

- `times::Vector{T}`: sorted vector of event times
- `tmin::T`: start time
- `tmax::T`: end time
- `marks::Vector{M}`: associated vector of event marks
- `dims::Vector{Int}`: associated vector of event dimensions
- `N::Int`: number of dimensions

# Construction

```julia
History(times, tmin, tmax[, marks])                    # univariate, one vector of times
History([times_1, ..., times_N], tmin, tmax[, marks])  # multivariate, one vector per dimension
History(times, tmin, tmax, marks, dims, N)             # generic, everything explicit
History(tmin, tmax, M[, N])                            # empty history with marks of type `M`
History(; times, tmin, tmax, marks=nothing)            # keyword form of the first two
```

The constructor validates its inputs and throws on any violation rather than
silently coercing them. With `check_args=true` (the default), it requires:

- `tmin < tmax`
- `length(times) == length(marks) == length(dims)`
- `issorted(times)`
- every event time lies in the half-open interval `[tmin, tmax)`
- no two events share a time *within the same dimension* (equal times across
  different dimensions are allowed, representing simultaneous events on
  different components of a multivariate process)
- if `dims` is provided, every value lies in `1:N`

Pass `check_args=false` to skip validation when the caller can guarantee the
invariants hold (e.g. for performance in inner simulation loops).
"""
struct History{T<:Real,M}
    times::Vector{T}
    tmin::T
    tmax::T
    marks::Vector{M}
    dims::Vector{Int}
    N::Int

    function History(
        times::AbstractVector{R1},
        tmin::R2,
        tmax::R3,
        marks::AbstractVector{M},
        dims::AbstractVector{Int},
        N::Int;
        check_args=true,
    ) where {R1<:Real,R2<:Real,R3<:Real,M}
        if check_args
            if tmin >= tmax
                throw(
                    DomainError(
                        (tmin, tmax),
                        "End of interval must be strictly larger than the start.",
                    ),
                )
            end
            if length(marks) != length(times) || length(dims) != length(times)
                throw(
                    DimensionMismatch(
                        "The fields `times`, `marks` and `dims` must have the same length."
                    ),
                )
            end
            if !isempty(times)
                if !issorted(times)
                    throw(
                        DomainError(
                            times, "Event times must be sorted in non-decreasing order."
                        ),
                    )
                end
                if times[1] < tmin || times[end] >= tmax
                    throw(
                        DomainError(
                            (times[1], times[end], tmin, tmax),
                            "All event times must lie in the half-open interval [tmin, tmax).",
                        ),
                    )
                end
                # Repeated event times are allowed only across different
                # dimensions (a simultaneous event in two components of a
                # multivariate process). Within a single dimension, two events
                # at the same time are pathological for a simple point process.
                for i in 2:length(times)
                    times[i] == times[i - 1] || continue
                    j = i - 1
                    while j >= 1 && times[j] == times[i]
                        if dims[j] == dims[i]
                            throw(
                                DomainError(
                                    (times[i], dims[i]),
                                    "Repeated event time within a single dimension.",
                                ),
                            )
                        end
                        j -= 1
                    end
                end
            end
            if any(d -> d < 1 || d > N, dims)
                throw(
                    DomainError(
                        dims,
                        "Event dimensions must be between 1 and N, where N is the number of dimensions of the history.",
                    ),
                )
            end
        end
        T = promote_type(R1, R2, R3)
        return new{T,M}(times, tmin, tmax, marks, dims, N)
    end
end

############ Contructors ################

# `times` and `marks` as vector of vectors
function History(
    times::AbstractVector{<:AbstractVector{R1}},
    tmin::R2,
    tmax::R3,
    marks::AbstractVector{<:AbstractVector};
    check_args=true,
) where {R1<:Real,R2<:Real,R3<:Real}
    if check_args && (
        length(marks) != length(times) ||
        any(i -> length(marks[i]) != length(times[i]), eachindex(times, marks))
    )
        throw(
            DimensionMismatch(
                "`times` and `marks` must have one vector per dimension, with matching lengths in every dimension.",
            ),
        )
    end
    vec_times = vcat(times...)
    vec_marks = vcat(marks...)
    perm = sortperm(vec_times)
    dims = [fill(i, length(times[i])) for i in 1:length(times)]
    vec_dims = vcat(dims...)
    return History(
        vec_times[perm],
        tmin,
        tmax,
        vec_marks[perm],
        vec_dims[perm],
        length(times);
        check_args=check_args,
    )
end

# `times` as vector of vectors, but no marks
function History(
    times::AbstractVector{<:AbstractVector{R1}}, tmin::R2, tmax::R3; check_args=true
) where {R1<:Real,R2<:Real,R3<:Real}
    marks = [fill(nothing, length(times[i])) for i in eachindex(times)]
    return History(times, tmin, tmax, marks; check_args=check_args)
end

# Univariate history with marks
function History(
    times::AbstractVector{R1}, tmin::R2, tmax::R3, marks::AbstractVector; check_args=true
) where {R1<:Real,R2<:Real,R3<:Real}
    dims = fill(one(Int), length(times))
    return History(times, tmin, tmax, marks, dims, 1; check_args=check_args)
end

# Univariate history with no marks
function History(
    times::AbstractVector{R1}, tmin::R2, tmax::R3; check_args=true
) where {R1<:Real,R2<:Real,R3<:Real}
    marks = fill(nothing, length(times))
    return History(times, tmin, tmax, marks; check_args=check_args)
end

# General keyword arguments
function History(; times, tmin, tmax, marks=nothing, check_args=true)
    if isnothing(marks)
        if eltype(times) <: Real
            marks = fill(nothing, length(times))
        else
            marks = [fill(nothing, length(times[i])) for i in eachindex(times)]
        end
    end
    return History(times, tmin, tmax, marks; check_args=check_args)
end

# Emtpy univariate history
function History(tmin::R1, tmax::R2, M::Type) where {R1,R2<:Real}
    R = promote_type(R1, R2)
    return History(R[], tmin, tmax, M[], Int[], 1; check_args=false)
end

# Empty multivariate history
function History(tmin::R1, tmax::R2, M::Type, N::Int) where {R1,R2<:Real}
    R = promote_type(R1, R2)
    return History(R[], tmin, tmax, M[], Int[], N; check_args=false)
end

# Transform one dimension of a multivariate history into a univariate history
function History(h::History, d::Int)
    if d < 1 || d > ndims(h)
        throw(
            DomainError(
                d, "Dimension `d` must be between 1 and $(ndims(h)) for this history."
            ),
        )
    end
    times = event_times(h, d)
    marks = event_marks(h, d)
    dims = fill(one(Int), length(times))
    return History(times, min_time(h), max_time(h), marks, dims, 1; check_args=false)
end

# Transform a vector of dimensions of a multivariate history into a new history
function History(h::History, ds::AbstractVector{Int})
    if any(ds .< 1) || any(ds .> ndims(h))
        throw(
            DomainError(
                (ds), "Dimensions must be between 1 and $(ndims(h)) for this history."
            ),
        )
    end
    times = [event_times(h, d) for d in ds]
    marks = [event_marks(h, d) for d in ds]
    return History(times, min_time(h), max_time(h), marks; check_args=false)
end

########### Methods ################

function Base.show(io::IO, h::History{T,M}) where {T,M}
    if ndims(h) == 1
        return print(
            io,
            "Univariate History{$T,$M} with $(nb_events(h)) events on interval [$(min_time(h)), $(max_time(h)))",
        )
    else
        return print(
            io,
            "$(ndims(h))-dimensional History{$T,$M} with $(nb_events(h)) events on interval [$(min_time(h)), $(max_time(h)))",
        )
    end
end

"""
    event_times(h)

Return the sorted vector of event times for `h`.
"""
event_times(h::History) = h.times

"""
    event_times(h, d)

Return the sorted vector of event times for `h` in dimension `d`.
"""
function event_times(h::History, d::Int)
    return h.times[h.dims .== d]
end

"""
    event_times(h, tmin, tmax)

Return the sorted vector of event times in the half-open interval `[tmin, tmax)` in `h`.
"""
function event_times(h::History, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(h.times, tmin)
    i_max = searchsortedfirst(h.times, tmax)
    return @view h.times[i_min:(i_max - 1)]
end

"""
    event_times(h, tmin, tmax, d)

Return the sorted vector of event times in the half-open interval `[tmin, tmax)` in dimension `d` of `h`.
"""
function event_times(h::History, tmin::Real, tmax::Real, d::Int)
    times = event_times(h, d)::AbstractVector
    i_min = searchsortedfirst(times, tmin)
    i_max = searchsortedfirst(times, tmax)
    return @view times[i_min:(i_max - 1)]
end

"""
    event_marks(h)

Return the vector of event marks for `h`, sorted according to their event times.
"""
event_marks(h::History) = h.marks

"""
    event_marks(h, d)

Return the vector of event marks in dimension `d` of `h`, sorted according to their event times.
"""
function event_marks(h::History, d::Int)
    return h.marks[h.dims .== d]
end

"""
    event_marks(h, tmin, tmax)

Return the sorted vector of marks of events in the half-open interval `[tmin, tmax)` in `h`.
"""
function event_marks(h::History, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(h.times, tmin)
    i_max = searchsortedfirst(h.times, tmax)
    return @view h.marks[i_min:(i_max - 1)]
end

"""
    event_marks(h, tmin, tmax, d)

Return the sorted vector of marks of events in the half-open interval `[tmin, tmax)` in dimension `d` of `h`.
"""
function event_marks(h::History, tmin::Real, tmax::Real, d::Int)
    marks = event_marks(h, d)
    times = event_times(h, d)::AbstractVector
    i_min = searchsortedfirst(times, tmin)
    i_max = searchsortedfirst(times, tmax)
    return @view marks[i_min:(i_max - 1)]
end

"""
    ndims(h)

Return the number of dimensions of `h`.
"""
Base.ndims(h::History) = h.N

"""
    event_dims(h)

Return the vector of event dimensions for `h`, sorted according to their event times.
"""
event_dims(h::History) = h.dims

"""
    event_dims(h, tmin, tmax)

Return the vector of event dimensions for events between `tmin` and `tmax` in `h`, sorted according to their event times.
"""
function event_dims(h::History, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(h.times, tmin)
    i_max = searchsortedfirst(h.times, tmax)
    return @view h.dims[i_min:(i_max - 1)]
end

"""
    min_time(h::History)

Return the starting time of `h` (not the same as the first event time).
"""
min_time(h::History) = h.tmin

"""
    max_time(h::History)

Return the end time of `h` (not the same as the last event time).
"""
max_time(h::History) = h.tmax

"""
    nb_events(h)

Count events in `h`.
"""
nb_events(h::History) = length(h.times)

"""
    nb_events(h, d)

Count events in dimension `d` of `h`.
"""
nb_events(h::History, d::Int) = count(==(d), h.dims)

"""
    nb_events(h, tmin, tmax)

Count events in `h` during the interval `[tmin, tmax)`.
"""
function nb_events(h::History, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(event_times(h), tmin)
    i_max = searchsortedfirst(event_times(h), tmax)
    return i_max - i_min
end

"""
    nb_events(h, tmin, tmax, d::Int)

Count events in dimension `d` of `h` during the interval `[tmin, tmax)`.
"""
function nb_events(h::History, tmin::Real, tmax::Real, d::Int)
    times = event_times(h, d)::AbstractVector
    i_min = searchsortedfirst(times, tmin)
    i_max = searchsortedfirst(times, tmax)
    return i_max - i_min
end

"""
    length(h)

Alias for `nb_events(h)`.
"""
Base.length(h::History) = nb_events(h)

"""
    has_events(h)

check the presence of events in `h`.
`args` can be used to specify dimension and/or time interval.
"""
has_events(h::History, args...) = nb_events(h, args...) > 0

"""
    isempty(h, args...)

check the absence of events in `h`.
`args` can be used to specify dimension and/or time interval.
"""
Base.isempty(h::History, args...) = !has_events(h, args...)

"""
    duration(h)

Compute the difference `h.tmax - h.tmin`.
"""
duration(h::History) = max_time(h) - min_time(h)

"""
    push!(h, t, m=nothing, d=nothing; check_args=true)

Add event `(t, m)` in dimension `d` inside the interval `[h.tmin, h.tmax)` at the end of
history `h`. For a univariate history, `d` can be omitted (or set to `1`).

With `check_args=true` (the default), the method checks that `h.tmin <= t < h.tmax`, that
`t` is not earlier than the last event of `h` in any dimension, that no other event of
dimension `d` occurs at time `t`, and (if `h` is multivariate) that `d ∈ 1:h.N`.
Pass `check_args=false` to skip these checks in trusted inner loops.

If a check fails, or if `t`, `m` or `d` cannot be converted to the element types of `h`,
an error is thrown and `h` is left unchanged.
"""
function Base.push!(h::History, t::Real, m, d::Int; check_args=true)
    if check_args && (d < 1 || d > ndims(h))
        throw(
            DomainError(
                d,
                "Event dimension must be between 1 and ndims(h) for a multivariate history.",
            ),
        )
    end
    # Convert everything before mutating `h`, so that a failed conversion cannot leave
    # `times`, `marks` and `dims` with different lengths.
    tc = convert(eltype(event_times(h)), t)
    mc = convert(eltype(event_marks(h)), m)
    if check_args
        if !(min_time(h) <= tc < max_time(h))
            throw(
                DomainError(
                    (t, min_time(h), max_time(h)),
                    "Event time must lie in the half-open interval [tmin, tmax).",
                ),
            )
        end
        if !isempty(event_times(h))
            if tc < event_times(h)[end]
                throw(
                    DomainError(
                        (t, event_times(h)[end]),
                        "Event time must not be earlier than the last event time of the history.",
                    ),
                )
            end
            # Equal times are allowed only across different dimensions
            if has_events(h, d) && event_times(h, d)[end] == tc
                throw(DomainError((t, d), "Repeated event time within a single dimension."))
            end
        end
    end
    push!(h.times, tc)
    push!(h.marks, mc)
    push!(h.dims, d)
    return nothing
end

function Base.push!(h::History, t::Real, m; check_args=true)
    return push!(h, t, m, 1; check_args=check_args)
end
function Base.push!(h::History, t::Real; check_args=true)
    return push!(h, t, nothing, 1; check_args=check_args)
end

"""
    append!(h, ts, ms)

Append events `(ts, ms)` inside the interval `[h.tmin, h.tmax)` at the end of history `h`.

With `check_args=true` (the default), `ts` must be sorted, lie in
`[h.tmin, h.tmax)`, start at or after the last existing event in `h`, and
have matching lengths with `ms` and `ds`. If `h` is multivariate, every
dimension in `ds` must be in `1:h.N`. Violations throw an `AssertionError`.
The caller's `ts`/`ms`/`ds` vectors are *not* mutated. Pass `check_args=false`
to skip these checks in trusted inner loops.
"""
function Base.append!(
    h::History,
    ts::AbstractVector{<:Real},
    ms::AbstractVector,
    ds::AbstractVector{<:Int};
    check_args=true,
)
    if isempty(ts)
        return nothing
    end
    if check_args
        @assert length(ts) == length(ms) == length(ds)
        @assert issorted(ts)
        @assert min_time(h) <= ts[1] && ts[end] < max_time(h)
        @assert isempty(h) || (event_times(h)[end] <= ts[1])
        @assert all(1 .<= ds .<= ndims(h))
    end
    append!(h.times, ts)
    append!(h.marks, ms)
    append!(h.dims, ds)
    return nothing
end

function Base.append!(
    h::History, ts::AbstractVector{<:Real}, ms::AbstractVector; check_args=true
)
    return append!(h, ts, ms, fill(one(Int), length(ts)); check_args=check_args)
end

function Base.append!(h::History, ts::AbstractVector{<:Real}, ; check_args=true)
    return append!(
        h, ts, fill(nothing, length(ts)), fill(one(Int), length(ts)); check_args=check_args
    )
end

"""
    cat(h1, h2)

If h1 and h2 are consecutive event histories, i.e., the end of
h1 coincides with the beginning of h2, then create a new event
history by concatenating h1 and h2.
"""
function Base.cat(h1::History, h2::History)
    if !(max_time(h1) ≈ min_time(h2))
        throw(
            DomainError(
                (max_time(h1), min_time(h2)),
                "End of h1's interval must coincide with start of h2's interval",
            ),
        )
    end
    if ndims(h1) != ndims(h2)
        throw(DimensionMismatch("h1 and h2 must have the same number of dimensions"))
    end
    times = [event_times(h1); event_times(h2)]
    marks = [event_marks(h1); event_marks(h2)]
    dims = [event_dims(h1); event_dims(h2)]
    return History(
        times, min_time(h1), max_time(h2), marks, dims, ndims(h1); check_args=false
    )
end

function Base.stack(h1::History, h2::History)
    if !(min_time(h1) ≈ min_time(h2))
        throw(
            DomainError(
                (min_time(h1), min_time(h2)), "The start of both histories must match"
            ),
        )
    end
    times = vcat(event_times(h1), event_times(h2))
    marks = vcat(event_marks(h1), event_marks(h2))
    dims = vcat(event_dims(h1), event_dims(h2) .+ ndims(h1))
    perm = sortperm(times)
    return History(
        times[perm],
        min_time(h1),
        max(max_time(h1), max_time(h2)),
        marks[perm],
        dims[perm],
        ndims(h1) + ndims(h2);
        check_args=false,
    )
end

"""
    time_change(h, Λ)

Apply the time rescaling `t -> Λ(t)` to history `h`.
"""
function time_change(h::History{T}, Λ) where {T}
    new_times = Λ.(event_times(h))
    new_marks = copy(event_marks(h))
    new_tmin = Λ(min_time(h))
    new_tmax = Λ(max_time(h))
    return History(; times=new_times, marks=new_marks, tmin=new_tmin, tmax=new_tmax)
end

"""
    split_into_chunks(h, chunk_duration)

Split `h` into a vector of consecutive histories with individual duration `chunk_duration`.
"""
function split_into_chunks(h::History{T,M}, chunk_duration) where {T,M}
    chunks = History{T,M}[]
    limits = collect(min_time(h):chunk_duration:max_time(h))
    # The last chunk must end exactly at `max_time(h)`, otherwise the events between
    # `limits[end]` and `max_time(h)` would be dropped. A last limit within rounding error of
    # `max_time(h)` is moved there instead of adding a tiny extra chunk. The tolerance is
    # relative to the chunk length (and to the precision of the times), not to the size of
    # the times, which would be far too large for e.g. Unix timestamps.
    tol = max(sqrt(eps(float(T))) * chunk_duration, 8 * eps(float(max_time(h))))
    if length(limits) > 1 && max_time(h) - limits[end] <= tol
        limits[end] = max_time(h)
    else
        push!(limits, max_time(h))
    end
    for (a, b) in zip(limits[1:(end - 1)], limits[2:end])
        times = [t for t in event_times(h) if a <= t < b]
        marks = [m for (t, m) in zip(event_times(h), event_marks(h)) if a <= t < b]
        dims = [d for (t, d) in zip(event_times(h), event_dims(h)) if a <= t < b]
        chunk = History(times, a, b, marks, dims, ndims(h); check_args=false)
        push!(chunks, chunk)
    end
    return chunks
end

"""
    max_mark(h; [init])

Return the largest event mark if it is larger than `init`, and `init` otherwise.
"""
max_mark(h::History; init=first(event_marks(h))) = maximum(event_marks(h); init=init)

"""
    min_mark(h; [init])

Return the smallest event mark if it is smaller than `init`, and `init` otherwise.
"""
min_mark(h::History; init=first(event_marks(h))) = minimum(event_marks(h); init=init)
