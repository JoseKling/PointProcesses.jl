@testset "Univariate History" begin
    # Constructors
    h_empty1 = History(0.0, 1.0, Nothing)
    @test h_empty1 isa UnivariateHistory{Float64,Nothing}
    @test ndims(h_empty1) == 1
    @test isempty(h_empty1)

    @test History(; times=sort(rand(3)), tmin=0.0, tmax=1.0) isa
        UnivariateHistory{Float64,Nothing}

    h = History([0.2, 0.8, 1.1], 0.0, 2.0, ["a", "b", "c"])
    @test h isa UnivariateHistory{Float64,String}

    # Access
    @test duration(h) == 2.0
    @test nb_events(h) == 3
    @test nb_events(h, 1.0, 2.0) == 1
    @test has_events(h)
    @test !has_events(h, 1.5, 2.0)
    @test min_mark(h) == "a"
    @test max_mark(h) == "c"
    @test event_times(h) == [0.2, 0.8, 1.1]
    @test event_times(h, 0.2, 0.8) == [0.2]
    @test event_times(h, 0.8, 0.2) == []
    @test event_times(h, nothing) == h.times
    # `event_times` and `event_marks` must agree on which dimensions exist
    @test event_times(h, 1) == h.times
    @test event_marks(h, 1) == h.marks
    @test length(event_times(h, 2)) == length(event_marks(h, 2)) == 0
    @test event_marks(h) == ["a", "b", "c"]
    @test event_marks(h, 0.2, 0.8) == ["a"]
    @test event_marks(h, 0.8, 0.2) == []
    @test ndims(h) == 1
    @test event_dims(h) == fill(nothing, 3)

    # Interface
    @test_throws DomainError push!(h, 100.0, "d")
    @test_throws DomainError push!(h, 100.0, "d", 2)
    @test_throws DomainError push!(h, 1.0, "d", 2)
    push!(h, 1.7, "d")

    @test has_events(h, 1.5, 2.0)

    # `d = 1` is accepted for a univariate history and stored as `nothing`
    h_d1 = History([0.2], 0.0, 2.0, ["a"])
    push!(h_d1, 1.8, "b", 1)
    @test event_dims(h_d1) == [nothing, nothing]
    @test event_times(h_d1, 1) == [0.2, 1.8]

    # Repeated time in a univariate history is rejected
    @test_throws DomainError push!(h, 1.7, "x")

    # A failed `push!` must leave the history unchanged
    h_nomarks = History(0.0, 10.0, Nothing)
    # (the conversion error type depends on the Julia version)
    @test_throws Exception push!(h_nomarks, 1.0, 2.5)
    @test length(h_nomarks.times) == length(h_nomarks.marks) == 0

    h2 = History(; times=[2.3], marks=["e"], tmin=2.0, tmax=2.5)
    @test string(h2) ==
        "UnivariateHistory{Float64,String} with 1 events on interval [2.0, 2.5)"

    h_cat = cat(h, h2)
    @test nb_events(h_cat) == 5
    @test duration(h_cat) == 2.5
    @test length(split_into_chunks(h_cat, 0.3)) == 9

    # When the last chunk limit is ≈ tmax but below it, no event may be dropped
    h_edge = History([0.5, 1.0], 0.0, 1.0 + 1e-12)
    chunks_edge = split_into_chunks(h_edge, 0.25)
    @test sum(nb_events, chunks_edge) == 2
    @test max_time(last(chunks_edge)) == max_time(h_edge)

    # Unix-timestamp times: the tolerance must not scale with the size of the times
    h_unix = History([1.7e9 + 5.0], 1.7e9, 1.7e9 + 10.0)
    chunks_unix = split_into_chunks(h_unix, 20.0)
    @test length(chunks_unix) == 1
    @test sum(nb_events, chunks_unix) == 1
    chunks_unix_3 = split_into_chunks(History([1.7e9 + 95.0], 1.7e9, 1.7e9 + 100.0), 30.0)
    @test length(chunks_unix_3) == 4
    @test duration(last(chunks_unix_3)) == 10
    @test sum(nb_events, chunks_unix_3) == 1
    # A tmax one rounding error above the last limit does not add a tiny chunk
    h_ulp = History([1.7e9 + 5.0], 1.7e9, nextfloat(1.7e9 + 10.0))
    @test length(split_into_chunks(h_ulp, 5.0)) == 2
    @test_throws DomainError cat(h, h)

    h_exp = time_change(h_cat, exp)
    @test duration(h_exp) == exp(2.5) - exp(0.0)

    append!(h2, [2.4, 2.45], ["f", "g"])
    @test h2.times == [2.3, 2.4, 2.45]
    @test h2.marks == ["e", "f", "g"]

    @test isa(History(sort(rand(3)), 0, BigFloat(1)), UnivariateHistory{BigFloat,Nothing})
    @test_throws DomainError History(sort(rand(3)), 1, 0)
    @test_throws DimensionMismatch History(sort(rand(3)), 0, 1, ["a", "b"])
    # Strict validation: events outside [tmin, tmax) must throw, not silently
    # discard. Same for unsorted times and same-time-same-dim repeats.
    @test_throws DomainError History([0.1, 1.1], 0, 1)
    @test_throws DomainError History([0.2, 0.1, 0.3], 0.0, 1.0)
    @test_throws DomainError History([0.1, 0.1], 0.0, 1.0)
end

@testset "Multivariate History" begin
    h_empty2 = History(0.0, 1.0, Nothing, 2)
    @test h_empty2 isa MultivariateHistory{Float64,Nothing}
    @test ndims(h_empty2) == 2
    @test isempty(h_empty2)

    @test string(h_empty2) ==
        "2-dimensional MultivariateHistory{Float64,Nothing} with 0 events on interval [0.0, 1.0)"

    @test History(; times=[sort(rand(3)), sort(rand(5))], tmin=0.0, tmax=1.0) isa
        MultivariateHistory{Float64,Nothing}

    h_univariate1 = History([sort(rand(3))], 0.0, 1.0, [rand(3)])
    h_univariate2 = MultivariateHistory(sort(rand(3)), 0.0, 1.0, rand(3), [1, 1, 1], 1)
    @test h_univariate1 isa UnivariateHistory
    @test h_univariate2 isa UnivariateHistory

    times1 = [0.1, 0.5]
    times2 = [0.2, 0.8]
    marks1 = ["a", "b"]
    marks2 = ["c", "d"]
    h_multi = History([times1, times2], 0.0, 1.0, [marks1, marks2])

    @test ndims(h_multi) == 2
    @test nb_events(h_multi) == 4
    @test event_times(h_multi) == [0.1, 0.2, 0.5, 0.8]
    @test event_marks(h_multi) == ["a", "c", "b", "d"]
    @test event_dims(h_multi) == [1, 2, 1, 2]

    h_multi1 = History(h_multi, 1)
    h_multi2 = History(h_multi, 2)

    @test event_times(h_multi1) == times1
    @test event_times(h_multi2) == times2
    @test event_marks(h_multi1) == marks1
    @test event_marks(h_multi2) == marks2

    @test event_dims(History([[0.5]], 0, 1)) == [nothing]

    # `History(h, d)` must reject dimensions the history does not have, instead of
    # returning times and marks of different lengths
    @test_throws DimensionMismatch History(h_multi, 3)
    @test_throws DomainError History(h_multi, 0)
    @test_throws MethodError History(History([0.2, 0.8], 0.0, 1.0, marks1), 2)

    @test_throws DomainError History(
        [1.0, 1.0, 2.0, 3.0, 4.0], 0.0, 5.0, fill(nothing, 5), [1, 1, 1, 2, 1], 2
    )
    @test_throws DomainError History(
        [1.0, 1.0, 1.0, 2.0, 3.0], 0.0, 5.0, fill(nothing, 5), [1, 2, 1, 2, 1], 2
    )

    # Test dimension-specific methods
    @test event_times(h_multi, 1) == [0.1, 0.5]
    @test event_times(h_multi, 2) == [0.2, 0.8]
    @test event_marks(h_multi, 1) == ["a", "b"]
    @test event_marks(h_multi, 2) == ["c", "d"]
    @test nb_events(h_multi, 1) == 2
    @test nb_events(h_multi, 2) == 2

    # Test time and dimension specific
    @test event_times(h_multi, 0.0, 0.3, 1) == [0.1]
    @test event_marks(h_multi, 0.0, 0.3, 2) == ["c"]
    @test nb_events(h_multi, 0.0, 0.3, 1) == 1
    @test event_dims(h_multi, 0.0, 0.3) == [1, 2]

    # Test cat with multiple dimension
    h_multi_slide = History([times1 .+ 1.0, times2 .+ 1.0], 1.0, 2.0, [marks1, marks2])
    h_multi_cat = cat(h_multi, h_multi_slide)
    @test ndims(h_multi_cat) == 2
    @test nb_events(h_multi_cat) == 8
    @test min_time(h_multi_cat) == 0.0
    @test max_time(h_multi_cat) == 2.0

    h_uni = History(sort(rand(3)) .+ 1.0, 1.0, 2.0, ["a", "b", "c"])
    h_3d = History([[1.1], [1.4], Float64[]], 1.0, 2.0, [["f"], ["g"], String[]])

    @test_throws DimensionMismatch cat(h_multi, h_uni)
    @test_throws DimensionMismatch cat(h_multi, h_3d)

    # Test push! with dimension
    @test_throws DomainError push!(h_multi, 1.0, "d", nothing)
    push!(h_multi, 0.85, "e", 1)
    @test nb_events(h_multi, 1) == 3
    @test event_marks(h_multi, 1) == ["a", "b", "e"]

    # push! must keep the whole history sorted, not just each dimension
    h_order = History([[5.0], [9.0]], 0.0, 10.0)
    @test_throws DomainError push!(h_order, 6.0, nothing, 1)
    @test event_times(h_order) == [5.0, 9.0]
    @test nb_events(h_order, 0.0, 7.0) == 1
    # Equal times are allowed across dimensions but not within one
    push!(h_order, 9.0, nothing, 1)
    @test event_times(h_order, 1) == [5.0, 9.0]
    @test_throws DomainError push!(h_order, 9.0, nothing, 1)
    @test_throws DomainError push!(h_order, 9.0, nothing, 2)

    # push! into a dimension that has no events yet
    h_inc = History(0.0, 10.0, Nothing, 2)
    push!(h_inc, 1.0, nothing, 1)
    push!(h_inc, 2.0, nothing, 2)
    @test event_times(h_inc, 1) == [1.0]
    @test event_times(h_inc, 2) == [2.0]

    # Marks must line up with times in every dimension
    @test_throws DimensionMismatch History([[0.1, 0.2], [0.3]], 0.0, 1.0, [[:a], [:b, :c]])
    @test_throws DimensionMismatch History([[0.1], [0.3]], 0.0, 1.0, [[:a]])

    # Test append! with dimensions
    @test_throws AssertionError append!(h_multi, [0.8, 0.9], ["f", "g"], [2, 1])
    append!(h_multi, Float64[])
    append!(h_multi, [0.9, 0.95], ["g", "f"], [1, 2])
    @test nb_events(h_multi) == 7
    @test event_times(h_multi, 1) == [0.1, 0.5, 0.85, 0.9]
    @test event_marks(h_multi, 1) == ["a", "b", "e", "g"]
    # append! now validates strictly: unsorted input must throw instead of
    # being silently re-sorted (and silently mutating the caller's vectors).
    @test_throws AssertionError append!(h_multi, [0.99, 0.97], ["x", "y"], [1, 2])
end
