using DiffEqFinancial
using Test
using StochasticDiffEq

@testset "Precompile workload API" begin
    problem = GeometricBrownianMotionProblem(0.03, 0.2, 100.0, (0.0, 1.0))
    @test problem.u0 == 100.0
    @test gbm_mean(0.03, 100.0, 0.0) == 100.0
    @test cir_stationary_mean(0.04) == 0.04
end

@testset "Keyword and positional calls share problem types" begin
    args = (0.5, 0.04, 0.1, 0.03, (0.0, 1.0))
    @test typeof(CIRProblem(args...)) == typeof(CIRProblem(args...; seed = UInt64(1)))
    heston_args = (0.03, 1.2, 0.2, 0.5, 0.25, [100.0, 0.04], (0.0, 1.0))
    @test typeof(HestonProblem(heston_args...)) ==
        typeof(HestonProblem(heston_args...; seed = UInt64(1)))
end

@testset "StochasticDiffEq precompile extension" begin
    @test Base.get_extension(DiffEqFinancial, :DiffEqFinancialStochasticDiffEqExt) !==
        nothing
end
