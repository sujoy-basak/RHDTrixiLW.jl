import TrixiLW: zhang_shu_flux_fix, limiter_zhang_shu!
using TrixiLW: @unpack, @threaded, AbstractMesh, DGSEM

@inline @inbounds function get_rdensity(eq::RHDEquations2D, u::AbstractArray)
   return u[1]
end

@inline @inbounds function get_q(eq::RHDEquations2D, u::AbstractArray)
   q = u[4] - sqrt(u[1]^2 + (u[2]^2 + u[3]^2))
   return q
end

function zhang_shu_flux_fix(eq::RHDEquations2D,
                            uprev,    # Solution at previous time level
                            ulow,     # low order update
                            Fn,       # Blended flux candidate
                            fn_inner, # Inner part of flux
                            fn,       # low order flux
                            c         # c is such that unew = u - c(fr-fl)
                            )
   uhigh = uprev - c * (Fn-fn_inner) # First candidate for high order update
   D_low, D_high = get_rdensity(eq, ulow), get_rdensity(eq, uhigh)
   eps = 0.1*D_low

   ratio = abs(eps-D_low)/(abs(D_high-D_low)+1e-20)
   theta = min(ratio, 1.0)
   if theta < 1.0
      Fn = theta*Fn + (1.0-theta)*fn # Second candidate for flux
   end
   uhigh = uprev - c * (Fn - fn_inner) # Second candidate for uhigh
   q_low, q_high = get_q(eq, ulow), get_q(eq, uhigh)
   eps   = 0.1*q_low

   ratio = abs(eps-q_low)/(abs(q_high-q_low) + 1e-20)
   theta = min(ratio, 1.0)
   if theta < 1.0
      Fn = theta*Fn + (1.0-theta)*fn # Final flux
   end
   return Fn
end

function limiter_zhang_shu!(u, threshold::Real, variable,
                            mesh::AbstractMesh{2}, equations::RHDEquations2D, dg::DGSEM, cache)
    @unpack weights = dg.basis
    @unpack inverse_jacobian = cache.elements

    @show threshold

    @threaded for element in eachelement(dg, cache)
        # determine minimum value
        value_min = typemax(eltype(u))
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations, dg, i, j, element)
            value_min = min(value_min, variable(u_node, equations))
        end

        # detect if limiting is necessary
        value_min < threshold || continue

        # compute mean value
        u_mean = zero(get_node_vars(u, equations, dg, 1, 1, element))
        total_volume = zero(eltype(u))
        for j in eachnode(dg), i in eachnode(dg)
            volume_jacobian = abs(inv(get_inverse_jacobian(inverse_jacobian, mesh,
                                                           i, j, element)))
            u_node = get_node_vars(u, equations, dg, i, j, element)
            u_mean += u_node * weights[i] * weights[j] * volume_jacobian
            total_volume += weights[i] * weights[j] * volume_jacobian
        end
        # normalize with the total volume
        u_mean = u_mean / total_volume

        # We compute the value directly with the mean values, as we assume that
        # Jensen's inequality holds (e.g. pressure for compressible Euler equations).
        value_mean = variable(u_mean, equations)
        theta = (value_mean - threshold) / (value_mean - value_min)
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations, dg, i, j, element)
            set_node_vars!(u, theta * u_node + (1 - theta) * u_mean,
                           equations, dg, i, j, element)
        end
    end

    return nothing
end

