
using RHDTrixiLW
using Printf

level = 5
refinement_level_array = zeros(Int,level)
refinement_level_array[1] = 4
for i in 2:level
    refinement_level_array[i] = refinement_level_array[i-1] + 1
end

Error_l1, Error_l2, Error_linf = zeros(level), zeros(level), zeros(level)
Order_l1, Order_l2, Order_linf = zeros(level-1), zeros(level-1), zeros(level-1)

sol = include("elixir_RHD_isentropic_vortex_p4est.jl")

errors = analysis_callback(sol)
errors_l1, errors_l2 = errors[1], errors[2]
Error_l2[1], Error_linf[1] = errors_l1[1], errors_l2[1] # Considering relativistic density D

for k=2:level
    local refinement_level = refinement_level_array[k]

    local mesh = P4estMesh(trees_per_dimension, polydeg=polydeg, mapping=mapping, initial_refinement_level=refinement_level, periodicity = (false, false))

    local semi = TrixiLW.SemidiscretizationHyperbolic(mesh,
                                            get_time_discretization(solver),
                                            equations, initial_condition,
                                            solver,
                                            boundary_conditions=boundary_conditions)

    local lw_update = TrixiLW.semidiscretize(semi, get_time_discretization(solver), tspan);

    local analysis_callback = AnalysisCallback(semi, interval=analysis_interval)

    local callbacks = (
                        analysis_callback, alive_callback,
                        save_solution, summary_callback,
                      )

    local sol = TrixiLW.solve_lwfr(lw_update, callbacks, dt_initial, tolerances,
                     #  time_step_computation = TrixiLW.Adaptive(),
                      time_step_computation = TrixiLW.CFLBased(cfl_number),
                    #   limiters=(; stage_limiter!)
                      );
    errors = analysis_callback(sol)
    errors_l1, errors_l2 = errors[1], errors[2]
    Error_l2[k], Error_linf[k] = errors_l1[1], errors_l2[1] # Considering relativistic density D
    grid_size_k, grid_size_km1 = 2^refinement_level_array[k], 2^refinement_level_array[k-1]
    @show Error_l2[k-1], Error_l2[k], grid_size_k, grid_size_km1
    Order_l2[k-1] = log(Error_l2[k-1]/Error_l2[k])/log(grid_size_k/grid_size_km1)
    Order_linf[k-1] = log(Error_linf[k-1]/Error_linf[k])/log(grid_size_k/grid_size_km1)
    println("l2_convergence rate = ", Order_l2)
    println("linf_convergence rate = ", Order_linf)
end

    @printf("Grids      &                 l2 Error              l2 Order                linf Error              linf Order \n")
    @printf("%2.0f X %2.0f     &       %2.5e       &        -           &        %2.5e       &          -    \\ \n", 2^refinement_level_array[1], 2^refinement_level_array[1], Error_l2[1], Error_linf[1] )
for k=2:level
    @printf("%2.0f X %2.0f     &       %2.5e       &     %2.5f        &        %2.5e       &       %2.5f \\ \n", 2^refinement_level_array[k], 2^refinement_level_array[k], Error_l2[k], Order_l2[k-1], Error_linf[k], Order_linf[k-1] )
end