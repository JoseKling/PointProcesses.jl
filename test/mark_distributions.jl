@testset "Distributions.jl" begin
    h = History(sort(rand(10)), 0, 1, rand(10))
    md = Normal()
    @test md isa PointProcessMarkDistribution
    @test mark_distribution(md, 0.0, 1, h) == Normal()
    @test fit(Normal, 1, h) isa Normal
    @test fit(Exponential, 1, h) isa Exponential
    @test densityof(md, 0.0, 1, h, 0.0) == densityof(md, 0.0)
    sample1 = sample_mark(Random.seed!(1), md, 0.0, 1, h)
    sample2 = rand(Random.seed!(1), Normal())
    @test sample1 == sample2
end

@testset "NoMarks" begin
    h = History(sort(rand(10)), 0, 1, rand(10))
    md = NoMarks()
    @test md isa AbstractMarkDistribution
    @test md isa PointProcessMarkDistribution
    @test mark_distribution(md, 0.0, 1, h) isa Dirac{Nothing}
    @test_throws "ArgumentError" fit(NoMarks, 1, h)
    # @test fit(NoMarks, rand(10), rand(10)) == NoMarks()
    @test densityof(md, 0.0, 1, h, 0.0) == 0.0
    @test densityof(md, 0.0, 1, h, nothing) == 1.0
    @test sample_mark(md, 0.0, 1, h) === nothing
    @test eltype(NoMarks()) == Nothing
end

@testset "Custom Mark Distribution" begin
    struct TestMark <: AbstractMarkDistribution
        t::Float64
    end

    h = History(0.0, 1.0, Float64)
    md = TestMark(1.0)

    @test_throws "not implemented" mark_distribution(md, 0.0, 1, h)
    @test_throws "not implemented" sample_mark(md, 0.0, 1, h)
    @test_throws "not implemented" eltype(md)
    @test_throws "not implemented" densityof(md, 0.0, 1, h, 0.0)

    PointProcesses.mark_distribution(md::TestMark, t, d::Int, h::History) = Normal(md.t)
    @test mark_distribution(md, 0.0, 1, h) == Normal(1.0)
    @test eltype(md) == Float64
    @test densityof(md, 0.0, 1, h, 0.0) == densityof(Normal(1.0), 0.0)
end
