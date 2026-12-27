module DiffEqFinancialStochasticDiffEqExt

using DiffEqFinancial: CIRProblem, GeometricBrownianMotionProblem, HestonProblem,
    OrnsteinUhlenbeckProblem
using PrecompileTools: @compile_workload
using StochasticDiffEq: EM, solve

@compile_workload begin
    heston = HestonProblem(0.03, 1.2, 0.2, 0.5, 0.25, [100.0, 0.04], (0.0, 1.0))
    # Fixed step only: the Heston noise process cannot be bridged after a rejected step.
    solve(heston, EM(); dt = 0.1)
    for prob in (
            GeometricBrownianMotionProblem(0.03, 0.2, 100.0, (0.0, 1.0)),
            OrnsteinUhlenbeckProblem(0.5, 1.0, 0.2, 0.0, (0.0, 1.0)),
            CIRProblem(0.5, 0.04, 0.1, 0.03, (0.0, 1.0)),
        )
        solve(prob, EM(); dt = 0.1)
        solve(prob)
    end
end

end
