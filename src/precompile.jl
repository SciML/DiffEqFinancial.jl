@setup_workload begin
    precompile_heston = HestonProblem(
        0.03, 1.2, 0.2, 0.5, 0.25, [100.0, 0.04], (0.0, 1.0);
        seed = UInt64(1)
    )
    @compile_workload begin
        # Calls without keyword arguments compile separately from calls with them.
        HestonProblem(0.03, 1.2, 0.2, 0.5, 0.25, [100.0, 0.04], (0.0, 1.0))
        precompile_gbm = GeometricBrownianMotionProblem(
            0.03, 0.2, 100.0, (0.0, 1.0)
        )
        precompile_ou = OrnsteinUhlenbeckProblem(0.5, 1.0, 0.2, 0.0, (0.0, 1.0))
        precompile_cir = CIRProblem(0.5, 0.04, 0.1, 0.03, (0.0, 1.0))
        CIRNoise(0.5, 0.04, 0.1, 0.0, 0.03)

        precompile_heston.f.f(
            similar(precompile_heston.u0),
            precompile_heston.u0,
            precompile_heston.p,
            0.5
        )
        precompile_heston.f.g(
            similar(precompile_heston.u0),
            precompile_heston.u0,
            precompile_heston.p,
            0.5
        )
        precompile_gbm.f(precompile_gbm.u0, precompile_gbm.p, 0.5)
        precompile_gbm.g(precompile_gbm.u0, precompile_gbm.p, 0.5)
        precompile_ou.f(precompile_ou.u0, precompile_ou.p, 0.5)
        precompile_ou.g(precompile_ou.u0, precompile_ou.p, 0.5)
        precompile_cir.f(precompile_cir.u0, precompile_cir.p, 0.5)
        precompile_cir.g(precompile_cir.u0, precompile_cir.p, 0.5)
        gbm_mean(0.03, 100.0, 0.5)
        gbm_variance(0.03, 0.2, 100.0, 0.5)
        ou_mean(0.5, 1.0, 0.0, 0.5)
        cir_variance(0.5, 0.04, 0.1, 0.03, 0.5)
        heston_variance_mean(1.2, 0.04, 0.04, 0.5)
    end
end
