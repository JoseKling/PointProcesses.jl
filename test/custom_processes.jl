struct FakePoisson <: AbstractPointProcess
    λ::Vector{Float64}
    mark_dists::Vector{NoMarks}

    function FakePoisson(λ::AbstractVector{R}) where {R<:Real}
        return new(λ, fill(NoMarks(), length(λ)))
    end
end

PointProcesses.mark_distribution(::FakePoisson, t, ::Int, ::History) = Dirac(nothing)

PointProcesses.ground_intensity(fmp::FakePoisson, t, d::Int, h::History) = fmp.λ[d]

function PointProcesses.integrated_ground_intensity(
    fmp::FakePoisson, a, b, d::Int, h::History
)
    return fmp.λ[d] * (b - a)
end

function PointProcesses.ground_intensity_bound(fmp::FakePoisson, t, d::Int, h::History)
    return (fmp.λ[d], Inf)
end

fmp = FakePoisson([1.0, 2.0])
h = History([rand(10), rand(10)], 0.0, 1.0)

@test ndims(fmp) == 2
@test mark_distribution(fmp, 1.0, h) == [Dirac(nothing), Dirac(nothing)]
@test ground_intensity(fmp, 1.0, h) == [1.0, 2.0]
@test integrated_ground_intensity(fmp, 0.0, 2.0, h) == [2.0, 4.0]
@test ground_intensity_bound(fmp, 1.0, h) == [(1.0, Inf), (2.0, Inf)]
@test intensity(fmp, nothing, 1.0, 1, h) == 1.0
@test intensity(fmp, nothing, 1.0, h) == [1.0, 2.0]
@test log_intensity(fmp, nothing, 1.0, 1, h) == 0.0
@test log_intensity(fmp, nothing, 1.0, h) == [0.0, log(2.0)]
h_transf = time_change(h, fmp)
@test event_times(h_transf, 1) == event_times(h, 1)
@test event_times(h_transf, 2) == event_times(h, 2) .* 2

# A history and a process with different numbers of dimensions must be rejected
# explicitly, instead of failing with a `BoundsError` deeper down
fmp3 = FakePoisson([1.0, 2.0, 3.0])
@test_throws DimensionMismatch time_change(h, fmp3)
@test_throws DimensionMismatch time_change(History([sort(rand(10))], 0.0, 1.0), fmp)
