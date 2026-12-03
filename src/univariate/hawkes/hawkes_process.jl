"""
    HawkesProcess{T<:Real}

Univariate Marked Hawkes process with exponential decay kernel and events independent of marks.

A Hawkes process is a self-exciting point process where each event increases the probability
of future events. The conditional intensity function is given by:

    λ(t) = μ + α ∑_{tᵢ < t} exp(-ω(t - tᵢ))

where the sum is over all previous event times tᵢ.

# Fields

- `μ::T`: baseline intensity (immigration rate)
- `α::T`: jump size (immediate increase in intensity after an event)  
- `ω::T`: decay rate (how quickly the excitement fades)

Conditions:
- μ, α, ω >= 0
- ψ = α/ω < 1 → Stability condition. ψ is the expected number of events each event generates

Following the notation from [Lewis2011](@cite).
"""
struct HawkesProcess{T<:Real,D<:PointProcessMarkDistribution} <: AbstractUnivariateProcess
    μ::T
    α::T
    ω::T
    mark_dist::D

    function HawkesProcess(
        μ::T1, α::T2, ω::T3, mark_dist::D
    ) where {T1,T2,T3<:Real,D<:PointProcessMarkDistribution}
        if any((μ, α, ω) .< 0)
            throw(DomainError((μ, α, ω), "All parameters must be non-negative."))
        elseif (α > 0 && α >= ω)
            throw(DomainError((α, ω), "Parameter α must be strictly smaller than ω"))
        end
        T = promote_type(T1, T2, T3)
        (μ_T, α_T, ω_T) = convert.(T, (μ, α, ω))
        return new{T,D}(μ_T, α_T, ω_T, mark_dist)
    end
end

HawkesProcess(μ, α, ω) = HawkesProcess(μ, α, ω, NoMarks())

function ground_intensity(hp::HawkesProcess, t, h::History)
    past_times = event_times(h, h.tmin, t)
    activation = sum(exp.(-hp.ω .* (t .- past_times)))
    return hp.μ + hp.α * activation
end

#=
Expected number of events directly triggered by each event, ψ = α/ω. A process with α = 0
is a Poisson process whatever ω is (including ω = 0), so it has ψ = 0 rather than 0/0.
=#
branching_ratio(hp::HawkesProcess) = iszero(hp.α) ? zero(hp.α) : hp.α / hp.ω

#=
Between events the intensity only decreases, so its value just after `t` (counting an
event at exactly `t`) bounds it until the next event. Ogata's algorithm recomputes the
bound after every candidate event, so the bound never needs to expire.
=#
function ground_intensity_bound(hp::HawkesProcess{T}, t::R, h::History) where {T,R<:Real}
    U = promote_type(T, float(R))
    times = event_times(h)
    past_times = @view times[1:searchsortedlast(times, t)]
    activation = sum(ti -> exp(-hp.ω * (t - ti)), past_times; init=zero(U))
    return (U(hp.μ + hp.α * activation), typemax(U))
end

function integrated_ground_intensity(hp::HawkesProcess{T}, h::History, a, b) where {T}
    U = promote_type(T, typeof(a), typeof(b))
    times = event_times(h, h.tmin, b)
    integral = zero(U)
    for ti in times
        # Integral of activation function. 'max(tmin - ti, 0)' corrects for events that occurred
        # inside or outside the interval [tmin, tmax].
        integral += (exp(-hp.ω * max(a - ti, 0)) - exp(-hp.ω * (b - ti)))
    end
    integral *= branching_ratio(hp)
    integral += hp.μ * (b - a) # Integral of base rate
    return integral
end

function DensityInterface.logdensityof(hp::HawkesProcess, h::History)
    A = zeros(nb_events(h)) # Vector A in Ozaki (1979)
    for i in 2:nb_events(h)
        A[i] = exp(-hp.ω * (h.times[i] - h.times[i - 1])) * (1 + A[i - 1])
    end
    sum_intensities_t = sum(log.(hp.μ .+ (hp.α .* A))) # Value of intensity at each event
    integral_base = hp.μ * duration(h)
    integral_kernels = branching_ratio(hp) * sum(1 .- exp.(-hp.ω .* (h.tmax .- h.times)))
    loglike_marks = sum(
        log(densityof(hp.mark_dist, t, h, m)) for (t, m) in zip(h.times, h.marks); init=0.0
    )
    return sum_intensities_t - integral_base - integral_kernels + loglike_marks
end

function time_change(h::History{R,M}, hp::HawkesProcess) where {R<:Real,M}
    T = float(R)
    n = nb_events(h)
    # With μ = 0 (e.g. a process fitted to an empty dimension) the rescaled window is the
    # empty interval [0, 0), which must not throw.
    if n == 0
        return History(
            T[], zero(T), T(hp.μ * duration(h)), event_marks(h); check_args=false
        )
    end
    times = zeros(T, n)

    # In this step, `times` is the vector A in Ozaki (1979)
    #     A[1] = 0, A[i] = exp(-ω(tᵢ - tᵢ₋₁)) (1 + A[i - 1])
    for i in 2:n
        times[i] = exp(-hp.ω * (h.times[i] - h.times[i - 1])) * (1 + times[i - 1])
    end
    tmax = exp(-hp.ω * (h.tmax - h.times[end])) * (1 + times[end])

    # Integral of the intensity corresponding to activation functions
    #    Λ(tₙ) - μtₙ  = (α/ω) ((n-1) - A[n])
    ψ = branching_ratio(hp)
    for i in eachindex(times)
        times[i] = ψ * ((i - 1) - times[i]) # Add contribution of activation functions
    end
    tmax = ψ * (n - tmax) # Add contribution of activation functions

    # Add integral of base intensity
    times .+= T.(hp.μ .* (h.times .- h.tmin))
    tmax += T(hp.μ * duration(h))

    return History(; times=times, marks=h.marks, tmin=zero(T), tmax=tmax, check_args=false) # A time re-scaled process starts at t=0
end
