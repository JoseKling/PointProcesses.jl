"""
    AbstractHistory{T<:Real,M}

Abstract supertype for linear event histories with temporal locations of type `T` and marks
of type `M`. Aliased as [`History`](@ref), which also acts as a factory constructor
returning either a [`UnivariateHistory`](@ref) or a [`MultivariateHistory`](@ref).

# Construction

```julia
History(times, tmin, tmax[, marks])                                      # univariate, one vector of times
History([times_1, ..., times_N], tmin, tmax[, [marks_1, ..., marks_N]])  # multivariate (or univariate if N == 1)
History(times, tmin, tmax, marks, dims, N)                               # generic, everything explicit
History(tmin, tmax, M[, N])                                              # empty history with marks of type `M`
History(; times, tmin, tmax, marks=nothing)                              # keyword form of the first two
History(h, d)                                                            # extract dimension `d` as UnivariateHistory
```

A plain vector of `times` always builds a [`UnivariateHistory`](@ref) (`ndims(h) == 1`);
the number of dimensions is never deduced from `dims`. Passing a vector of `N` time
vectors builds a `UnivariateHistory` when `N == 1` and a [`MultivariateHistory`](@ref)
when `N > 1`.

All constructors validate their inputs when `check_args=true` (the default) and throw on
any violation rather than silently coercing them:

- `N >= 1`
- `tmin < tmax`
- `length(times) == length(marks)` (and `== length(dims)` for multivariate histories)
- `issorted(times)`
- every event time lies in the half-open interval `[tmin, tmax)`
- no two events share a time *within the same dimension* (equal times across different
  dimensions are allowed, representing simultaneous events on different components of a
  multivariate process)
- for multivariate histories, every value in `dims` lies in `1:N`

Pass `check_args=false` to skip validation when the caller can guarantee the invariants
hold (e.g. for performance in inner simulation loops).
"""
abstract type AbstractHistory{T<:Real,M} end

# Shared interval, length, ordering, and bounds check for history constructors.
function _check_history_inputs(
    times::AbstractVector{<:Real}, tmin::Real, tmax::Real, marks::AbstractVector
)
    if tmin >= tmax
        throw(
            DomainError(
                (tmin, tmax), "End of interval must be strictly larger than the start."
            ),
        )
    end
    if length(marks) != length(times)
        throw(
            DimensionMismatch("The fields `times` and `marks` must have the same length.")
        )
    end
    if !isempty(times)
        if !issorted(times)
            throw(DomainError(times, "Event times must be sorted in non-decreasing order."))
        end
        if times[1] < tmin || times[end] >= tmax
            throw(
                DomainError(
                    (times[1], times[end], tmin, tmax),
                    "All event times must lie in the half-open interval [tmin, tmax).",
                ),
            )
        end
    end
    return nothing
end

"""
    UnivariateHistory{T<:Real,M} <: AbstractHistory{T,M}

Univariate linear event history with temporal locations of type `T` and marks of type `M`.

# Fields

- `times::Vector{T}`: sorted vector of event times
- `tmin::T`: start time
- `tmax::T`: end time
- `marks::Vector{M}`: associated vector of event marks

# Construction

```julia
UnivariateHistory(times, tmin, tmax[, marks]; check_args=true)
UnivariateHistory(; times, tmin, tmax, marks=nothing, check_args=true)
UnivariateHistory(tmin, tmax, M)
```

See [`AbstractHistory`](@ref) for the validation rules enforced when `check_args=true`.
"""
struct UnivariateHistory{T<:Real,M} <: AbstractHistory{T,M}
    times::Vector{T}
    tmin::T
    tmax::T
    marks::Vector{M}

    function UnivariateHistory(
        times::AbstractVector{R1},
        tmin::R2,
        tmax::R3,
        marks::AbstractVector{M};
        check_args::Bool=true,
    ) where {R1<:Real,R2<:Real,R3<:Real,M}
        if check_args
            _check_history_inputs(times, tmin, tmax, marks)
            for i in 2:length(times)
                if times[i] == times[i - 1]
                    throw(DomainError(times[i], "Repeated events in History."))
                end
            end
        end
        T = promote_type(R1, R2, R3)
        return new{T,M}(times, tmin, tmax, marks)
    end
end

"""
    MultivariateHistory{T<:Real,M} <: AbstractHistory{T,M}

Multivariate linear event history with temporal locations of type `T`, marks of type `M`,
and `N` dimensions.

# Fields

- `times::Vector{T}`: sorted vector of event times across all dimensions
- `tmin::T`: start time
- `tmax::T`: end time
- `marks::Vector{M}`: associated vector of event marks
- `dims::Vector{Int}`: associated vector of event dimensions in `1:N`
- `N::Int`: number of dimensions

# Construction

```julia
MultivariateHistory(times, tmin, tmax, marks, dims, N; check_args=true)
```

See [`AbstractHistory`](@ref) for the validation rules enforced when `check_args=true`.
"""
struct MultivariateHistory{T<:Real,M} <: AbstractHistory{T,M}
    times::Vector{T}
    tmin::T
    tmax::T
    marks::Vector{M}
    dims::Vector{Int}
    N::Int

    function MultivariateHistory(
        times::AbstractVector{R1},
        tmin::R2,
        tmax::R3,
        marks::AbstractVector{M},
        dims::AbstractVector{<:Integer},
        N::Int;
        check_args::Bool=true,
    ) where {R1<:Real,R2<:Real,R3<:Real,M}
        if check_args
            if N < 1
                throw(DomainError(N, "Number of dimensions `N` must be at least 1."))
            end
            _check_history_inputs(times, tmin, tmax, marks)
            if length(dims) != length(times)
                throw(
                    DimensionMismatch(
                        "The fields `times`, `marks` and `dims` must have the same length."
                    ),
                )
            end
            if !isempty(times)
                # Repeated event times are allowed only across different dimensions
                # (a simultaneous event in two components of a multivariate process).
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
                if any(d -> d < 1 || d > N, dims)
                    throw(
                        DomainError(
                            dims,
                            "Event dimensions must be between 1 and N, where N is the number of dimensions of the history.",
                        ),
                    )
                end
            end
        end
        T = promote_type(R1, R2, R3)
        if N == 1
            return UnivariateHistory(times, tmin, tmax, marks)
        end
        return new{T,M}(times, tmin, tmax, marks, dims, N)
    end
end

################ Constructors ###################
# `History` is the factory for both `UnivariateHistory` and `MultivariateHistory`

# Marked univariate history
function History(
    times::AbstractVector{<:Real},
    tmin::Real,
    tmax::Real,
    marks::AbstractVector;
    check_args::Bool=true,
)
    return UnivariateHistory(times, tmin, tmax, marks; check_args=check_args)
end

# Univariate history with no marks
function History(
    times::AbstractVector{<:Real}, tmin::Real, tmax::Real; check_args::Bool=true
)
    marks = fill(nothing, length(times))
    return History(times, tmin, tmax, marks; check_args=check_args)
end

# Empty history with `N` dimensions and marks of type M
function History(tmin::R1, tmax::R2, M::Type, N::Int=1) where {R1<:Real,R2<:Real}
    R = promote_type(R1, R2)
    if N == 1
        return UnivariateHistory(R[], tmin, tmax, M[]; check_args=false)
    else
        return MultivariateHistory(R[], tmin, tmax, M[], Int[], N; check_args=false)
    end
end

# Marked multivariate history. Main constructor when using vectors of vectors
function History(
    times::AbstractVector{<:AbstractVector{<:Real}},
    tmin::Real,
    tmax::Real,
    marks::AbstractVector{<:AbstractVector};
    check_args::Bool=true,
)
    N = length(times)
    if check_args
        if N != length(marks)
            throw(
                DimensionMismatch(
                    "`times` has $N dimensions, but `marks` has $(length(marks)) dimensions.",
                ),
            )
        end
        for i in 1:N
            _check_history_inputs(times[i], tmin, tmax, marks[i])
        end
    end
    vec_times = reduce(vcat, times)
    vec_marks = reduce(vcat, marks)
    perm = sortperm(vec_times)
    dims = [fill(i, length(times[i])) for i in eachindex(times)]
    vec_dims = reduce(vcat, dims)
    return MultivariateHistory(
        vec_times[perm],
        tmin,
        tmax,
        vec_marks[perm],
        vec_dims[perm],
        length(times);
        check_args=check_args,
    )
end

# Multivariate history with no marks
function History(
    times::AbstractVector{<:AbstractVector{<:Real}},
    tmin::Real,
    tmax::Real;
    check_args::Bool=true,
)
    marks = [fill(nothing, length(times[i])) for i in eachindex(times)]
    return History(times, tmin, tmax, marks; check_args=check_args)
end

# Convenience. Same arguments as `MultivariateHistory`
function History(
    times::AbstractVector{<:Real},
    tmin::Real,
    tmax::Real,
    marks::AbstractVector,
    dims::AbstractVector{<:Integer},
    N::Int;
    check_args::Bool=true,
)
    return MultivariateHistory(times, tmin, tmax, marks, dims, N; check_args=check_args)
end

# Generic keyworded constructor
function History(; times, tmin, tmax, marks=nothing, check_args::Bool=true)
    if eltype(times) <: AbstractVector{<:Real} # if is multivariate
        if isnothing(marks)
            marks = [fill(nothing, length(times[i])) for i in 1:length(times)]
        end
    else
        if isnothing(marks)
            marks = fill(nothing, length(times))
        end
    end
    return History(times, tmin, tmax, marks; check_args=check_args)
end

# Convert a dimension of a multivariate history into a univariate history
function History(h::MultivariateHistory{T,M}, d::Int) where {T<:Real,M}
    if ndims(h) < d
        throw(
            DimensionMismatch("History has $(ndims(h)) dimensions. Asked for dimension $d.")
        )
    end
    if d < 1
        throw(DomainError(d, "Invalid dimension. Dimesions start at 1."))
    end
    # The type asserts pin down the element types of the views, which the compiler cannot
    # infer from the unparametrized `h`.
    return UnivariateHistory(
        event_times(h, d)::AbstractVector{T},
        min_time(h),
        max_time(h),
        event_marks(h, d)::AbstractVector{M},
    )
end

############# Methods ##################

function Base.show(io::IO, h::UnivariateHistory{T,M}) where {T,M}
    return print(
        io,
        "UnivariateHistory{$T,$M} with $(nb_events(h)) events on interval [$(h.tmin), $(h.tmax))",
    )
end

function Base.show(io::IO, h::MultivariateHistory{T,M}) where {T,M}
    return print(
        io,
        "$(ndims(h))-dimensional MultivariateHistory{$T,$M} with $(nb_events(h)) events on interval [$(h.tmin), $(h.tmax))",
    )
end

"""
    event_times(h)

Return the sorted vector of event times for `h`.
"""
event_times(h::AbstractHistory) = h.times

"""
    event_times(h, d)

Return the sorted vector (or view) of event times for `h` in dimension `d`.
For a [`UnivariateHistory`](@ref), `d` may be `1` or `nothing` (any other `Int` returns an
empty view).
"""
function event_times(h::UnivariateHistory, d::Union{Int,Nothing})
    # This condition must match `event_marks(h, d)` so times and marks agree in length.
    return (isnothing(d) || d == 1) ? h.times : (@view h.times[1:0])
end

function event_times(h::MultivariateHistory, d::Int)
    return @view h.times[h.dims .== d]
end

"""
    event_times(h, tmin, tmax)

Return a view of the sorted event times in the half-open interval `[tmin, tmax)` in `h`.
"""
function event_times(h::AbstractHistory, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(h.times, tmin)::Int
    i_max = searchsortedfirst(h.times, tmax)::Int
    return @view h.times[i_min:(i_max - 1)]
end

"""
    event_times(h, tmin, tmax, d)

Return a view of the sorted event times in the half-open interval `[tmin, tmax)` in
dimension `d` of `h`.
"""
function event_times(h::AbstractHistory, tmin::Real, tmax::Real, d::Int)
    times = event_times(h, d)::AbstractVector
    i_min = searchsortedfirst(times, tmin)::Int
    i_max = searchsortedfirst(times, tmax)::Int
    return @view times[i_min:(i_max - 1)]
end

"""
    event_marks(h)

Return the vector of event marks for `h`, sorted according to their event times.
"""
event_marks(h::AbstractHistory) = h.marks

"""
    event_marks(h, d)

Return the vector (or view) of event marks in dimension `d` of `h`, sorted according to
their event times. For a [`UnivariateHistory`](@ref), `d` may be `1` or `nothing` (any other
`Int` returns an empty view).
"""
function event_marks(h::UnivariateHistory, d::Union{Int,Nothing})
    return (isnothing(d) || d == 1) ? h.marks : (@view h.marks[1:0])
end

function event_marks(h::MultivariateHistory, d::Int)
    return @view h.marks[h.dims .== d]
end

"""
    event_marks(h, tmin, tmax)

Return a view of the marks of events in the half-open interval `[tmin, tmax)` in `h`,
sorted according to their event times.
"""
function event_marks(h::AbstractHistory, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(h.times, tmin)::Int
    i_max = searchsortedfirst(h.times, tmax)::Int
    return @view h.marks[i_min:(i_max - 1)]
end

"""
    event_marks(h, tmin, tmax, d)

Return a view of the marks of events in the half-open interval `[tmin, tmax)` in dimension
`d` of `h`, sorted according to their event times.
"""
function event_marks(h::AbstractHistory, tmin::Real, tmax::Real, d::Int)
    marks = event_marks(h, d)
    times = event_times(h, d)::AbstractVector
    i_min = searchsortedfirst(times, tmin)::Int
    i_max = searchsortedfirst(times, tmax)::Int
    return @view marks[i_min:(i_max - 1)]
end

"""
    ndims(h::AbstractHistory)

Return the number of dimensions of `h` (`1` for [`UnivariateHistory`](@ref), `h.N` for
[`MultivariateHistory`](@ref)).
"""
Base.ndims(::UnivariateHistory) = 1
Base.ndims(h::MultivariateHistory) = h.N

"""
    event_dims(h)

Return the vector of event dimensions for `h`, sorted according to their event times.
For a [`UnivariateHistory`](@ref), this returns a vector of `nothing` of length
`nb_events(h)`.
"""
event_dims(h::UnivariateHistory) = fill(nothing, length(h.times))
event_dims(h::MultivariateHistory) = h.dims

"""
    event_dims(h, tmin, tmax)

Return the event dimensions for events in `[tmin, tmax)` in `h`, sorted according to their
event times.
"""
function event_dims(h::UnivariateHistory, tmin::Real, tmax::Real)
    return fill(nothing, nb_events(h, tmin, tmax))
end

function event_dims(h::MultivariateHistory, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(h.times, tmin)::Int
    i_max = searchsortedfirst(h.times, tmax)::Int
    return @view h.dims[i_min:(i_max - 1)]
end

"""
    min_time(h::AbstractHistory)

Return the starting time of `h` (not the same as the first event time).
"""
min_time(h::AbstractHistory) = h.tmin

"""
    max_time(h::AbstractHistory)

Return the end time of `h` (not the same as the last event time).
"""
max_time(h::AbstractHistory) = h.tmax

"""
    nb_events(h)

Count events in `h`.
"""
nb_events(h::AbstractHistory) = length(h.times)

"""
    nb_events(h, d)

Count events in dimension `d` of `h`.
"""
nb_events(h::UnivariateHistory, d::Int) = d == 1 ? length(h.times) : 0
nb_events(h::MultivariateHistory, d::Int) = count(==(d), h.dims)

"""
    nb_events(h, tmin, tmax)

Count events in `h` during the interval `[tmin, tmax)`.
"""
function nb_events(h::AbstractHistory, tmin::Real, tmax::Real)
    i_min = searchsortedfirst(event_times(h), tmin)::Int
    i_max = searchsortedfirst(event_times(h), tmax)::Int
    return i_max - i_min
end

"""
    nb_events(h, tmin, tmax, d::Int)

Count events in dimension `d` of `h` during the interval `[tmin, tmax)`.
"""
function nb_events(h::AbstractHistory, tmin::Real, tmax::Real, d::Int)
    times = event_times(h, d)::AbstractVector
    i_min = searchsortedfirst(times, tmin)::Int
    i_max = searchsortedfirst(times, tmax)::Int
    return i_max - i_min
end

"""
    length(h)

Alias for `nb_events(h)`.
"""
Base.length(h::AbstractHistory) = nb_events(h)

"""
    has_events(h, args...)

Check the presence of events in `h`.
`args` can be used to specify dimension and/or time interval.
"""
has_events(h::AbstractHistory, args...) = nb_events(h, args...) > 0

"""
    isempty(h, args...)

Check the absence of events in `h`.
`args` can be used to specify dimension and/or time interval.
"""
Base.isempty(h::AbstractHistory, args...) = !has_events(h, args...)

"""
    duration(h)

Compute the difference `max_time(h) - min_time(h)`.
"""
duration(h::AbstractHistory) = max_time(h) - min_time(h)

# Shared validation for appending a single event time `tc` at the end of `h`.
function _check_push_time(h::AbstractHistory, tc::Real, t::Real)
    if !(h.tmin <= tc < h.tmax)
        throw(
            DomainError(
                (t, h.tmin, h.tmax),
                "Event time must lie in the half-open interval [tmin, tmax).",
            ),
        )
    end
    if !isempty(h.times) && tc < h.times[end]
        throw(
            DomainError(
                (t, h.times[end]),
                "Event time must not be earlier than the last event time of the history.",
            ),
        )
    end
    return nothing
end

"""
    push!(h::AbstractHistory, t, m=nothing, d=nothing; check_args=true)

Add event `(t, m)` (in dimension `d` for a [`MultivariateHistory`](@ref)) inside the
interval `[min_time(h), max_time(h))` at the end of history `h`. For a
[`UnivariateHistory`](@ref), `d` can be omitted (or set to `1`).

With `check_args=true` (the default), the method checks that `min_time(h) <= t < max_time(h)`,
that `t` is not earlier than the last event of `h` in any dimension, that no other event of
the same dimension occurs at time `t`, and (for `MultivariateHistory`) that `d ∈ 1:ndims(h)`.
Pass `check_args=false` to skip these checks in trusted inner loops.
"""
function Base.push!(
    h::UnivariateHistory, t::Real, m=nothing, d=nothing; check_args::Bool=true
)
    if check_args && !(isnothing(d) || (d isa Integer && d == 1))
        throw(
            DomainError(
                d, "Event dimension must be `nothing` or `1` for a univariate history."
            ),
        )
    end
    # Convert before mutating `h` so a failed conversion leaves `times` and `marks` aligned.
    tc = convert(eltype(h.times), t)
    mc = convert(eltype(h.marks), m)
    if check_args
        _check_push_time(h, tc, t)
        if !isempty(h.times) && tc == h.times[end]
            throw(DomainError(t, "Repeated events in History."))
        end
    end
    push!(h.times, tc)
    push!(h.marks, mc)
    return nothing
end

function Base.push!(
    h::MultivariateHistory, t::Real, m=nothing, d=nothing; check_args::Bool=true
)
    if check_args && !(d isa Integer && 1 <= d <= h.N)
        throw(
            DomainError(
                d, "Event dimension must be between 1 and h.N for a multivariate history."
            ),
        )
    end
    # Convert everything before mutating `h`, so that a failed conversion cannot leave
    # `times`, `marks` and `dims` with different lengths.
    tc = convert(eltype(h.times), t)
    mc = convert(eltype(h.marks), m)
    dc = convert(eltype(h.dims), d)
    if check_args
        _check_push_time(h, tc, t)
        if !isempty(h.times)
            # Equal times are allowed only across different dimensions. Since `h.times`
            # is sorted and `tc >= h.times[end]`, only the trailing events can be at `tc`.
            i = lastindex(h.times)
            while i >= firstindex(h.times) && h.times[i] == tc
                if h.dims[i] == dc
                    throw(
                        DomainError(
                            (t, d), "Repeated event time within a single dimension."
                        ),
                    )
                end
                i -= 1
            end
        end
    end
    push!(h.times, tc)
    push!(h.marks, mc)
    push!(h.dims, dc)
    return nothing
end

"""
    append!(h::UnivariateHistory, ts, [ms]; check_args=true)
    append!(h::MultivariateHistory, ts, ms, ds; check_args=true)

Append events `(ts, ms)` (and dimensions `ds` for a [`MultivariateHistory`](@ref)) inside
the interval `[min_time(h), max_time(h))` at the end of history `h`.

With `check_args=true` (the default), `ts` must be sorted, lie in
`[min_time(h), max_time(h))`, start at or after the last existing event in `h` (strictly
after for [`UnivariateHistory`](@ref)), and have matching lengths with `ms` (and `ds`). For
a `MultivariateHistory`, every dimension in `ds` must be an integer in `1:ndims(h)`, with
no repeated event times within the same dimension. Violations throw an `AssertionError`.
The caller's `ts`/`ms`/`ds` vectors are *not* mutated. Pass `check_args=false` to skip
these checks in trusted inner loops.
"""
function Base.append!(
    h::UnivariateHistory,
    ts::AbstractVector{<:Real},
    ms=fill(nothing, length(ts)),
    ds=fill(nothing, length(ts));
    check_args::Bool=true,
)
    isempty(ts) && return nothing
    if check_args
        @assert length(ts) == length(ms) == length(ds)
        @assert issorted(ts)
        @assert h.tmin <= ts[1] && ts[end] < h.tmax
        @assert isempty(h) || (h.times[end] < ts[1])
        @assert all(i -> ts[i] > ts[i - 1], 2:length(ts))
        @assert eltype(ds) == Nothing || all(d -> isnothing(d) || d == 1, ds)
    end
    append!(h.times, ts)
    append!(h.marks, ms)
    return nothing
end

function Base.append!(
    h::MultivariateHistory,
    ts::AbstractVector{<:Real},
    ms=fill(nothing, length(ts)),
    ds=fill(nothing, length(ts));
    check_args::Bool=true,
)
    isempty(ts) && return nothing
    if check_args
        @assert length(ts) == length(ms) == length(ds)
        @assert issorted(ts)
        @assert h.tmin <= ts[1] && ts[end] < h.tmax
        @assert isempty(h) || (h.times[end] <= ts[1])
        @assert all(d -> d isa Integer && 1 <= d <= h.N, ds)
        if !isempty(h) && h.times[end] == ts[1]
            i = lastindex(h.times)
            while i >= firstindex(h.times) && h.times[i] == ts[1]
                @assert h.dims[i] != ds[1]
                i -= 1
            end
        end
        for i in 2:length(ts)
            ts[i] == ts[i - 1] || continue
            j = i - 1
            while j >= 1 && ts[j] == ts[i]
                @assert ds[j] != ds[i]
                j -= 1
            end
        end
    end
    append!(h.times, ts)
    append!(h.marks, ms)
    append!(h.dims, ds)
    return nothing
end

"""
    cat(h1, h2)

If `h1` and `h2` are consecutive event histories with the same number of dimensions (i.e.
`max_time(h1) ≈ min_time(h2)` and `ndims(h1) == ndims(h2)`), return a new history by
concatenating `h1` and `h2`.
"""
function Base.cat(h1::UnivariateHistory, h2::UnivariateHistory)
    if !(max_time(h1) ≈ min_time(h2))
        throw(
            DomainError(
                (max_time(h1), min_time(h2)),
                "Histories must be consecutive, that is, h2 start must coincide with h1 end.",
            ),
        )
    end
    return UnivariateHistory(
        [h1.times; h2.times], h1.tmin, h2.tmax, [h1.marks; h2.marks]; check_args=false
    )
end

function Base.cat(h1::MultivariateHistory, h2::MultivariateHistory)
    if ndims(h1) != ndims(h2)
        throw(DimensionMismatch("h1 and h2 must have the same number of dimensions"))
    end
    if !(max_time(h1) ≈ min_time(h2))
        throw(
            DomainError(
                (max_time(h1), min_time(h2)),
                "Histories must be consecutive, that is, h2 start must coincide with h1 end.",
            ),
        )
    end
    if ndims(h1) != ndims(h2)
        throw(DimensionMismatch("h1 and h2 must have the same number of dimensions"))
    end
    return MultivariateHistory(
        [h1.times; h2.times],
        h1.tmin,
        h2.tmax,
        [h1.marks; h2.marks],
        [h1.dims; h2.dims],
        ndims(h1);
        check_args=false,
    )
end

# Without this catch-all, a mixed univariate/multivariate call would fall back to
# `Base.cat(X...; dims)` and fail with a confusing `UndefKeywordError(:dims)` instead of
# a `MethodError`. Throw an explicit `DimensionMismatch` instead.
function Base.cat(h1::AbstractHistory, h2::AbstractHistory)
    return throw(
        DimensionMismatch(
            "h1 has $(ndims(h1)) dimensions, but h2 has $(ndims(h2)) dimensions."
        ),
    )
end

"""
    time_change(h::UnivariateHistory, Λ)

Apply the time rescaling `t -> Λ(t)` to univariate history `h`.
"""
function time_change(h::UnivariateHistory{T,M}, Λ) where {T,M}
    new_times = Λ.(event_times(h))
    new_marks = copy(event_marks(h))
    new_tmin = Λ(min_time(h))
    new_tmax = Λ(max_time(h))
    return UnivariateHistory(new_times, new_tmin, new_tmax, new_marks)
end

function _chunk_limits(h::AbstractHistory{T}, chunk_duration) where {T}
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
    return limits
end

"""
    split_into_chunks(h, chunk_duration)

Split `h` into a vector of consecutive histories with individual duration `chunk_duration`.
"""
function split_into_chunks(h::AbstractHistory{T,M}, chunk_duration) where {T,M}
    H = typeof(h)
    chunks = H[]
    limits = _chunk_limits(h, chunk_duration)
    for (a, b) in zip(limits[1:(end - 1)], limits[2:end])
        times = [t for t in event_times(h) if a <= t < b]
        marks = [m for (t, m) in zip(event_times(h), event_marks(h)) if a <= t < b]
        chunk = History(times, a, b, marks; check_args=false)
        push!(chunks, chunk)
    end
    return chunks
end

"""
    max_mark(h; [init])

Return the largest event mark if it is larger than `init`, and `init` otherwise.
"""
function max_mark(h::AbstractHistory; init=first(event_marks(h)))
    return maximum(event_marks(h); init=init)
end

"""
    min_mark(h; [init])

Return the smallest event mark if it is smaller than `init`, and `init` otherwise.
"""
function min_mark(h::AbstractHistory; init=first(event_marks(h)))
    return minimum(event_marks(h); init=init)
end
