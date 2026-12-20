using Aqua
using Documenter
using JuliaFormatter
using Pkg
using PointProcesses
using Random
using Test

Random.seed!(63)

DocMeta.setdocmeta!(PointProcesses, :DocTestSetup, :(using PointProcesses); recursive=true)

@testset verbose = true "PointProcesses.jl meta tests" begin
    @testset verbose = false "Code Formatting" begin
        if VERSION >= v"1.10"
            @test JuliaFormatter.format(PointProcesses; verbose=false, overwrite=false)
        end
    end
    @testset verbose = false "Code quality (Aqua.jl)" begin
        Aqua.test_all(PointProcesses; ambiguities=false, deps_compat=(; check_extras=false))
    end
    @testset verbose = false "Code Linting" begin
        # Skip JET on Julia pre-releases (where JET typically hasn't caught up
        # yet and there is no compatible JET version to resolve against). JET is
        # not listed in test/Project.toml's [deps] for the same reason, having
        # it there would make `Pkg.test` fail at the resolution step on
        # prereleases, before this guard ever runs. Install on demand only when
        # we're on a stable Julia.
        if isempty(VERSION.prerelease)
            Pkg.add("JET")
            @eval using JET
            JET.test_package(PointProcesses; target_modules=(PointProcesses,))
        end
    end
    @testset verbose = false "Doctests" begin
        doctest(PointProcesses)
    end
end
