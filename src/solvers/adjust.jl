using TrixiLW.Trixi: False, get_node_vars, set_node_vars!, multiply_add_to_node_vars!
(
using TrixiLW: @.., get_contravariant_matrix, contravariant_flux, calc_source, 
calc_source_t_N12, calc_source_t_N34, calc_source_tt_N23, calc_source_ttt_N34, calc_source_tt_N4, calc_source_tttt_N4,
    nvariables
)

function create_scaling_cache(eq::RHDEquations2D, degree)
    nd = degree + 1
    nt = Threads.nthreads()

    if degree == 2
        scaling_array_size = 2
    else
        scaling_array_size = 4
    end

    # Construct `cache_size` number of objects with `constructor`
    # and store them in an SVector
    function alloc(constructor, cache_size)
        SVector{cache_size}(constructor(undef) for _ in Base.OneTo(cache_size))
    end

    # Create the result of `alloc` for each thread. Basically,
    # for each thread, construct `cache_size` number of objects with
    # `constructor` and store them in an SVector
    function alloc_for_threads(constructor, cache_size)
        nt = Threads.nthreads()
        SVector{nt}([alloc(constructor, cache_size) for _ in Base.OneTo(nt)])
    end

    MArr = MArray{Tuple{nvariables(eq), nd, nd}, Float64}
    scaling_arrays = alloc_for_threads(MArr, scaling_array_size)

    scaling_cache = (; scaling_arrays)
    return scaling_cache
end

@inline @inbounds function get_rdensity(u)
   return u[1]
end

@inline @inbounds function get_q(u)
   q = u[4]-sqrt(u[1]^2+u[2]^2+u[3]^2)
   return q
end

@inbounds function correct_variable_adjust!(eq::RHDEquations2D, variable, u_nad, u_ad, eps_)

    var_min = 1e-13
    
    var_ad = variable(u_ad)
    var_min = min(var_min, var_ad)
    if var_min < 0.0
        @show variable
        println("Adjustment of the flux arguments failed")
        throw(DomainError((var_min)))
    end

    eps = min(var_min, eps_)

    var_nad = variable(u_nad)

   theta = 1.0
   if var_nad < eps
      deno = abs(var_nad - var_ad)
      if deno < 1e-13
         deno = deno +1e-20
      end
      ratio = abs(eps - var_ad)/deno
      theta = min(ratio, 1.0)
   end

    if theta < 1.0
        for v in 1:size(u_nad)[1]
            u_nad[v] = theta * u_nad[v] + (1 - theta) * u_ad[v]
        end
    end
end

@inbounds function adjust!(eq::RHDEquations2D, u_nad_node, u_ad_node, dg::DGSEM) #CHANGE WITH SCALLING OF um,up,...
   if eq.adjust_flux_arg == 0
      return nothing
   else
 
        if eq.adjust_flux_arg == 1 #Scale
            eps_ = 1e-13
            correct_variable_adjust!(eq, get_rdensity, u_nad_node, u_ad_node, eps_) 
            correct_variable_adjust!(eq, get_q, u_nad_node, u_ad_node, eps_) 
        elseif eq.adjust_flux_arg == 2 #Replace
            if ~is_admissible(u_nad_node, eq)
                u_nad_node .= u_ad_node
            end
        else
            @assert false "Flux argument adjustment input is not correct"
        end
    end
    return nothing
end