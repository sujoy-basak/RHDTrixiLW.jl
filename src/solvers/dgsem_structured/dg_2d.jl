using TrixiLW.Trixi
using TrixiLW.Trixi: False, get_node_vars, set_node_vars!, multiply_add_to_node_vars!
using TrixiLW: @..
import TrixiLW: lw_volume_kernel_1!, lw_volume_kernel_2!, lw_volume_kernel_3!, lw_volume_kernel_4!

function lw_volume_kernel_1!(du, u, t, dt, tolerances,
                                 element,
                                 mesh::Union{StructuredMesh{2}, UnstructuredMesh2D,
                                             P4estMesh{2}},
                                 nonconservative_terms::False, source_terms, equations::RHDEquations2D,
                                 dg::DGSEM{<:Any, <:Any, <:Any, <:Union{TrixiLW.VolumeIntegralFR{TrixiLW.LW},
                                 TrixiLW.VolumeIntegralFRShockCapturing{TrixiLW.LW,
                                                                <:Any}}},
                                 cache, alpha = true)
        # true * [some floating point value] == [exactly the same floating point value]
        # This can (hopefully) be optimized away due to constant propagation.
        @unpack derivative_dhat, derivative_matrix = dg.basis
        @unpack contravariant_vectors, inverse_jacobian, node_coordinates = cache.elements
        @unpack lw_res_cache, element_cache = cache
        @unpack cell_arrays = lw_res_cache
        @unpack elements = cache # To access cache.U and cache.F
        refresh!(arr) = fill!(arr, zero(eltype(u)))
        id = Threads.threadid()
        Ftilde, Gtilde, ut, U, up, um,
        ftildet, gtildet, S, u_np1, u_np1_low = cell_arrays[id]
        refresh!.((ut, ftildet, gtildet))
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations, dg, i, j, element)

            Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)

            flux1, flux2, cv_flux1, cv_flux2 = contravariant_flux(u_node, Ja, equations)

            set_node_vars!(element_cache.F, flux1, equations, dg, 1, i, j, element)
            set_node_vars!(element_cache.F, flux2, equations, dg, 2, i, j, element)

            set_node_vars!(Ftilde, cv_flux1, equations, dg, i, j)
            for ii in eachnode(dg)
                # ut              += -lam * D * f for each variable
                # i.e.,  ut[ii,j] += -lam * Dm[ii,i] f[i,j] (sum over i)
                multiply_add_to_node_vars!(ut, -dt * derivative_matrix[ii, i], cv_flux1,
                                           equations, dg, ii, j)
            end

            set_node_vars!(Gtilde, cv_flux2, equations, dg, i, j)
            for jj in eachnode(dg)
                # C += -lam*g*Dm' for each variable
                # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
                multiply_add_to_node_vars!(ut, -dt * derivative_matrix[jj, j], cv_flux2,
                                           equations, dg, i, jj)
            end

            Trixi.set_node_vars!(u_np1, u_node, equations, dg, i, j)
            Trixi.set_node_vars!(u_np1_low, u_node, equations, dg, i, j)

            Trixi.set_node_vars!(um, u_node, equations, dg, i, j)
            Trixi.set_node_vars!(up, u_node, equations, dg, i, j)
            Trixi.set_node_vars!(U, u_node, equations, dg, i, j)
        end
        # Scale ut
        for j in eachnode(dg), i in eachnode(dg)
            inv_jacobian = inverse_jacobian[i, j, element]
            for v in eachvariable(equations)
                ut[v, i, j] *= inv_jacobian
            end
        end

        # Add source term contribution to ut and some to S
        for j in eachnode(dg), i in eachnode(dg)
            # Add source term contribution to ut
            x = get_node_coords(node_coordinates, equations, dg, i, j, element)
            u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
            s_node = calc_source(u_node, x, t, source_terms, equations, dg, cache)
            Trixi.set_node_vars!(S, s_node, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(ut, dt, s_node, equations, dg, i, j) # has no jacobian factor
        end

        for j in eachnode(dg), i in eachnode(dg)
            ut_node = Trixi.get_node_vars(ut, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(U, 0.5, ut_node, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(up, 1.0, ut_node, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(um, -1.0, ut_node, equations, dg, i, j)

            u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
            @views adjust!(equations, up[:, i, j], u_node, dg)
            @views adjust!(equations, um[:, i, j], u_node, dg)

            um_node = Trixi.get_node_vars(um, equations, dg, i, j)
            up_node = Trixi.get_node_vars(up, equations, dg, i, j)
            Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
            fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
            fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)

            ft = 0.5 * (fp - fm)
            gt = 0.5 * (gp - gm)

            # Updating u_np1_low here
            F_ = Trixi.get_node_vars(Ftilde, equations, dg, i, j)
            G_ = Trixi.get_node_vars(Gtilde, equations, dg, i, j)

            for ii in eachnode(dg)
                inv_jacobian = inverse_jacobian[ii, j, element]
                # res              += -lam * D * F for each variable
                # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
                Trixi.multiply_add_to_node_vars!(u_np1_low,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[ii, i],
                                                 F_, equations, dg, ii, j)
            end

            for jj in eachnode(dg)
                inv_jacobian = inverse_jacobian[i, jj, element]
                # C += -lam*g*Dm' for each variable
                # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
                Trixi.multiply_add_to_node_vars!(u_np1_low,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[jj, j],
                                                 G_, equations, dg, i, jj)
            end

            # TODO - Check the source term contribution
            S_node = Trixi.get_node_vars(S, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(u_np1_low, 1.0, S_node, equations, dg, i, j)

            # UPDATING u_np1_low ENDS!!!

            multiply_add_to_node_vars!(ftildet, 0.5, cv_fp, equations, dg, i, j)
            multiply_add_to_node_vars!(ftildet, -0.5, cv_fm, equations, dg, i, j)
            multiply_add_to_node_vars!(gtildet, 0.5, cv_gp, equations, dg, i, j)
            multiply_add_to_node_vars!(gtildet, -0.5, cv_gm, equations, dg, i, j)

            multiply_add_to_node_vars!(element_cache.F, 0.5, ft, equations, dg, 1, i, j,
                                       element)
            multiply_add_to_node_vars!(element_cache.F, 0.5, gt, equations, dg, 2, i, j,
                                       element)
            ftildet_node = Trixi.get_node_vars(ftildet, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(Ftilde,
                                             0.5, ftildet_node,
                                             equations, dg, i, j)
            gtildet_node = Trixi.get_node_vars(gtildet, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(Gtilde,
                                             0.5, gtildet_node,
                                             equations, dg, i, j)
            Ftilde_node = Trixi.get_node_vars(Ftilde, equations, dg, i, j)
            Gtilde_node = Trixi.get_node_vars(Gtilde, equations, dg, i, j)

            for ii in eachnode(dg)
                # res              += -lam * D * F for each variable
                # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
                Trixi.multiply_add_to_node_vars!(du, alpha * derivative_dhat[ii, i],
                                                 Ftilde_node, equations, dg, ii, j, element)

                Trixi.multiply_add_to_node_vars!(u_np1,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[ii, i],
                                                 Ftilde_node, equations, dg, ii, j)
            end

            for jj in eachnode(dg)
                # C += -lam*g*Dm' for each variable
                # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
                Trixi.multiply_add_to_node_vars!(du, alpha * derivative_dhat[jj, j],
                                                 Gtilde_node, equations, dg, i, jj, element)

                Trixi.multiply_add_to_node_vars!(u_np1,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[jj, j],
                                                 Gtilde_node, equations, dg, i, jj)
            end

            x = get_node_coords(node_coordinates, equations, dg, i, j, element)
            st = calc_source_t_N12(up_node, um_node, x, t, dt, source_terms, equations,
                                   dg, cache)
            Trixi.multiply_add_to_node_vars!(S, 0.5, st, equations, dg, i, j)

            # TODO - update to v1.8 and call with @inline
            # Give u1_ or U depending on dissipation model
            U_node = Trixi.get_node_vars(U, equations, dg, i, j)

            # Ub = UT * V
            # Ub[j] += ∑_i UT[j,i] * V[i] = ∑_i U[i,j] * V[i]
            Trixi.set_node_vars!(element_cache.U, U_node, equations, dg, i, j, element)

            S_node = Trixi.get_node_vars(S, equations, dg, i, j)
            inv_jacobian = inverse_jacobian[i, j, element]
            Trixi.multiply_add_to_node_vars!(du, -1.0 / inv_jacobian, S_node, equations, dg,
                                             i, j, element)
            Trixi.multiply_add_to_node_vars!(u_np1, 1.0, S_node, equations, dg, i, j)
        end

        @unpack temporal_errors = cache
        @unpack abstol, reltol = tolerances
        temporal_errors[element] = zero(dt)
        for j in eachnode(dg), i in eachnode(dg)
            u_np1_node = Trixi.get_node_vars(u_np1, equations, dg, i, j)
            u_np1_low_node = Trixi.get_node_vars(u_np1_low, equations, dg, i, j)
            # u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
            for v in eachvariable(equations)
                temporal_errors[element] += ((u_np1_node[v] - u_np1_low_node[v])
                                             /
                                             (abstol +
                                              reltol * max(abs(u_np1_node[v]),
                                                  abs(u_np1_low_node[v]))))^2
            end
        end

   return nothing
end

 function lw_volume_kernel_2!(du, u, t, dt, tolerances,
                                 element,
                                 mesh::Union{StructuredMesh{2}, UnstructuredMesh2D,
                                             P4estMesh{2}},
                                 nonconservative_terms::False, source_terms, equations::RHDEquations2D,
                                 dg::DGSEM{<:Any, <:Any, <:Any, <:Union{TrixiLW.VolumeIntegralFR{TrixiLW.LW},
                                 TrixiLW.VolumeIntegralFRShockCapturing{TrixiLW.LW,
                                                                <:Any}}},
                                 cache, alpha = true)
        # true * [some floating point value] == [exactly the same floating point value]
        # This can (hopefully) be optimized away due to constant propagation.
        @unpack derivative_dhat, derivative_matrix = dg.basis
        @unpack contravariant_vectors, inverse_jacobian, node_coordinates = cache.elements
        @unpack lw_res_cache, element_cache = cache
        @unpack cell_arrays = lw_res_cache
        @unpack elements = cache # To access cache.U and cache.F
        refresh!(arr) = fill!(arr, zero(eltype(u)))
        id = Threads.threadid()
        f, g, ftilde, gtilde, Ftilde, Gtilde, ut, utt, U,
        up, um, S, u_np1, u_np1_low = cell_arrays[id]
        refresh!.((ut, utt))

        scaling_cache = create_scaling_cache(equations, 2)
        @unpack scaling_arrays = scaling_cache
        um_old, up_old = scaling_arrays[id]

        for j in eachnode(dg), i in eachnode(dg)
            u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)

            Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)

            flux1, flux2, cv_flux1, cv_flux2 = contravariant_flux(u_node, Ja, equations)

            Trixi.set_node_vars!(element_cache.F, flux1, equations, dg, 1, i, j, element)
            Trixi.set_node_vars!(element_cache.F, flux2, equations, dg, 2, i, j, element)
            Trixi.set_node_vars!(f, flux1, equations, dg, i, j)
            Trixi.set_node_vars!(g, flux2, equations, dg, i, j)

            Trixi.set_node_vars!(Ftilde, cv_flux1, equations, dg, i, j)
            Trixi.set_node_vars!(ftilde, cv_flux1, equations, dg, i, j)

            for ii in eachnode(dg)
                # ut              += -lam * D * f for each variable
                # i.e.,  ut[ii,j] += -lam * Dm[ii,i] f[i,j] (sum over i)
                Trixi.multiply_add_to_node_vars!(ut, -dt * derivative_matrix[ii, i],
                                                 cv_flux1, equations, dg, ii, j)
            end
            Trixi.set_node_vars!(Gtilde, cv_flux2, equations, dg, i, j)
            Trixi.set_node_vars!(gtilde, cv_flux2, equations, dg, i, j)
            for jj in eachnode(dg)
                # C += -lam*g*Dm' for each variable
                # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
                Trixi.multiply_add_to_node_vars!(ut, -dt * derivative_matrix[jj, j],
                                                 cv_flux2, equations, dg, i, jj)
            end

            Trixi.set_node_vars!(u_np1, u_node, equations, dg, i, j)
            Trixi.set_node_vars!(u_np1_low, u_node, equations, dg, i, j)

            Trixi.set_node_vars!(um, u_node, equations, dg, i, j)
            Trixi.set_node_vars!(up, u_node, equations, dg, i, j)
            Trixi.set_node_vars!(U, u_node, equations, dg, i, j)
        end
        # Scale ut
        for j in eachnode(dg), i in eachnode(dg)
            inv_jacobian = inverse_jacobian[i, j, element]
            for v in eachvariable(equations)
                ut[v, i, j] *= inv_jacobian
            end
        end

        # Add source term contribution to ut and some to S
        for j in eachnode(dg), i in eachnode(dg)
            # Add source term contribution to ut
            x = get_node_coords(node_coordinates, equations, dg, i, j, element)
            u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
            s_node = calc_source(u_node, x, t, source_terms, equations, dg, cache)
            Trixi.set_node_vars!(S, s_node, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(ut, dt, s_node, equations, dg, i, j) # has no jacobian factor
        end

        for j in eachnode(dg), i in eachnode(dg)
            ut_node = Trixi.get_node_vars(ut, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(U,
                                             0.5, ut_node,
                                             equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(up, 1.0, ut_node, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(um, -1.0, ut_node, equations, dg, i, j)

            u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
            @views adjust!(equations, up[:, i, j], u_node, dg)
            @views adjust!(equations, um[:, i, j], u_node, dg)

            um_node = Trixi.get_node_vars(um, equations, dg, i, j)
            up_node = Trixi.get_node_vars(up, equations, dg, i, j)
            Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
            fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
            fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)

            f_t = 0.5 * (fp - fm)
            g_t = 0.5 * (gp - gm)
            ftilde_t = 0.5 * (cv_fp - cv_fm)
            gtilde_t = 0.5 * (cv_gp - cv_gm)

            Trixi.multiply_add_to_node_vars!(element_cache.F, 0.5, f_t, equations, dg, 1, i,
                                             j, element)
            Trixi.multiply_add_to_node_vars!(element_cache.F, 0.5, g_t, equations, dg, 2, i,
                                             j, element)
            Trixi.multiply_add_to_node_vars!(Ftilde, 0.5, ftilde_t, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(Gtilde, 0.5, gtilde_t, equations, dg, i, j)
            for ii in eachnode(dg)
                # res              += -lam * D * F for each variable
                # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
                Trixi.multiply_add_to_node_vars!(utt, -dt * derivative_matrix[ii, i],
                                                 ftilde_t, equations, dg, ii, j)
            end

            for jj in eachnode(dg)
                # C += -lam*g*Dm' for each variable
                # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
                Trixi.multiply_add_to_node_vars!(utt, -dt * derivative_matrix[jj, j],
                                                 gtilde_t, equations, dg, i, jj)
            end
        end

        # Apply Jacobian to utt
        for j in eachnode(dg), i in eachnode(dg)
            inv_jacobian = inverse_jacobian[i, j, element]
            for v in eachvariable(equations)
                utt[v, i, j] *= inv_jacobian
            end
        end

        # Add source term contribution to utt and some to S
        for j in eachnode(dg), i in eachnode(dg)
            # Add source term contribution to ut
            um_node = Trixi.get_node_vars(um, equations, dg, i, j)
            up_node = Trixi.get_node_vars(up, equations, dg, i, j)
            x = get_node_coords(node_coordinates, equations, dg, i, j, element)
            st = calc_source_t_N12(up_node, um_node, x, t, dt, source_terms,
                                   equations, dg, cache)
            Trixi.multiply_add_to_node_vars!(S, 0.5, st, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(utt, dt, st, equations, dg, i, j) # has no jacobian factor
        end

        up_old .= up
        um_old .= um

        for j in eachnode(dg), i in eachnode(dg)
            utt_node = Trixi.get_node_vars(utt, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(U, 1.0 / 6.0, utt_node, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(up, 0.5, utt_node, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(um, 0.5, utt_node, equations, dg, i, j)

            up_old_node = Trixi.get_node_vars(up_old, equations, dg, i, j)
            um_old_node = Trixi.get_node_vars(um_old, equations, dg, i, j)
            @views adjust!(equations, up[:, i, j], up_old_node, dg)
            @views adjust!(equations, um[:, i, j], um_old_node, dg)

            f_node, g_node = Trixi.get_node_vars(f, equations, dg, i, j),
                             Trixi.get_node_vars(g, equations, dg, i, j)
            ftilde_node = Trixi.get_node_vars(ftilde, equations, dg, i, j)
            gtilde_node = Trixi.get_node_vars(gtilde, equations, dg, i, j)
            u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
            um_node = Trixi.get_node_vars(um, equations, dg, i, j)
            up_node = Trixi.get_node_vars(up, equations, dg, i, j)
            Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
            fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
            fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
            f_tt, g_tt = fp - 2.0 * f_node + fm, gp - 2.0 * g_node + gm
            ftilde_tt, gtilde_tt = cv_fp - 2.0 * ftilde_node + cv_fm,
                                   cv_gp - 2.0 * gtilde_node + cv_gm

            # Updating u_np1_low here
            F_ = Trixi.get_node_vars(Ftilde, equations, dg, i, j)
            G_ = Trixi.get_node_vars(Gtilde, equations, dg, i, j)

            for ii in eachnode(dg)
                inv_jacobian = inverse_jacobian[ii, j, element]
                # res              += -lam * D * F for each variable
                # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
                Trixi.multiply_add_to_node_vars!(u_np1_low,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[ii, i],
                                                 F_, equations, dg, ii, j)
            end

            for jj in eachnode(dg)
                inv_jacobian = inverse_jacobian[i, jj, element]
                # C += -lam*g*Dm' for each variable
                # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
                Trixi.multiply_add_to_node_vars!(u_np1_low,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[jj, j],
                                                 G_, equations, dg, i, jj)
            end

            # TODO - Check the source term contribution
            S_node = Trixi.get_node_vars(S, equations, dg, i, j)
            Trixi.multiply_add_to_node_vars!(u_np1_low, 1.0, S_node, equations, dg, i, j)
            # UPDATING u_np1_low ENDS!!!

            Trixi.multiply_add_to_node_vars!(Ftilde, 1.0 / 6.0, ftilde_tt, equations, dg, i,
                                             j)
            Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 6.0, f_tt, equations,
                                             dg, 1, i, j, element)
            Trixi.multiply_add_to_node_vars!(Gtilde, 1.0 / 6.0, gtilde_tt, equations, dg, i,
                                             j)
            Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 6.0, g_tt, equations,
                                             dg, 2, i, j, element)

            Ftilde_node = Trixi.get_node_vars(Ftilde, equations, dg, i, j)
            Gtilde_node = Trixi.get_node_vars(Gtilde, equations, dg, i, j)
            for ii in eachnode(dg)
                # res              += -lam * D * F for each variable
                # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
                Trixi.multiply_add_to_node_vars!(du, alpha * derivative_dhat[ii, i],
                                                 Ftilde_node, equations, dg, ii, j, element)

                Trixi.multiply_add_to_node_vars!(u_np1,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[ii, i],
                                                 Ftilde_node, equations, dg, ii, j)
            end

            for jj in eachnode(dg)
                # C += -lam*g*Dm' for each variable
                # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
                Trixi.multiply_add_to_node_vars!(du, alpha * derivative_dhat[jj, j],
                                                 Gtilde_node, equations, dg, i, jj, element)

                Trixi.multiply_add_to_node_vars!(u_np1,
                                                 -dt * inv_jacobian *
                                                 derivative_matrix[jj, j],
                                                 Gtilde_node, equations, dg, i, jj)
            end

            x = get_node_coords(node_coordinates, equations, dg, i, j, element)
            stt = calc_source_tt_N23(u_node, up_node, um_node, x, t, dt, source_terms,
                                     equations, dg, cache)
            Trixi.multiply_add_to_node_vars!(S, 1.0 / 6.0, stt, equations, dg, i, j)

            # TODO - update to v1.8 and call with @inline
            # Give u1_ or U depending on dissipation model
            U_node = Trixi.get_node_vars(U, equations, dg, i, j)

            # Ub = UT * V
            # Ub[j] += ∑_i UT[j,i] * V[i] = ∑_i U[i,j] * V[i]
            Trixi.set_node_vars!(element_cache.U, U_node, equations, dg, i, j, element)

            S_node = Trixi.get_node_vars(S, equations, dg, i, j)
            inv_jacobian = inverse_jacobian[i, j, element]
            Trixi.multiply_add_to_node_vars!(du, -1.0 / inv_jacobian, S_node, equations, dg,
                                             i, j, element)
            Trixi.multiply_add_to_node_vars!(u_np1, 1.0, S_node, equations, dg, i, j)
        end

        @unpack temporal_errors = cache
        @unpack abstol, reltol = tolerances
        temporal_errors[element] = zero(dt)
        for j in eachnode(dg), i in eachnode(dg)
            u_np1_node = Trixi.get_node_vars(u_np1, equations, dg, i, j)
            u_np1_low_node = Trixi.get_node_vars(u_np1_low, equations, dg, i, j)
            # u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
            for v in eachvariable(equations)
                temporal_errors[element] += ((u_np1_node[v] - u_np1_low_node[v])
                                             /
                                             (abstol +
                                              reltol * max(abs(u_np1_node[v]),
                                                  abs(u_np1_low_node[v]))))^2
            end
        end

        return nothing
    end


function lw_volume_kernel_3!(du, u, t, dt, tolerances,
                                 element,
                                 mesh::Union{StructuredMesh{2}, UnstructuredMesh2D,
                                             P4estMesh{2}},
                                 nonconservative_terms::False, source_terms, equations::RHDEquations2D,
                                 dg::DGSEM{<:Any, <:Any, <:Any, <:Union{TrixiLW.VolumeIntegralFR{TrixiLW.LW},
                                 TrixiLW.VolumeIntegralFRShockCapturing{TrixiLW.LW,
                                                                <:Any}}},
                                 cache, alpha = true)
    # true * [some floating point value] == [exactly the same floating point value]
    # This can (hopefully) be optimized away due to constant propagation.
    @unpack derivative_dhat, derivative_matrix = dg.basis
    @unpack contravariant_vectors, inverse_jacobian, node_coordinates = cache.elements
    @unpack element_cache, lw_res_cache = cache
    @unpack cell_arrays = lw_res_cache
    @unpack elements = cache # To access cache.U and cache.F
    refresh!(arr) = fill!(arr, zero(eltype(u)))
    id = Threads.threadid()
    f, g, ftilde, gtilde, Ftilde, Gtilde, ut, utt, uttt, U,
    up, um, upp, umm, S, u_np1, u_np1_low = cell_arrays[id]
    refresh!.((ut, utt, uttt))

    scaling_cache = create_scaling_cache(equations, 3)
    @unpack scaling_arrays = scaling_cache
    um_old, up_old, umm_old, upp_old = scaling_arrays[id]

   for j in eachnode(dg), i in eachnode(dg)
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)

      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)

      flux1, flux2, cv_flux1, cv_flux2 = contravariant_flux(u_node, Ja, equations)

      Trixi.set_node_vars!(element_cache.F, flux1, equations, dg, 1, i, j, element)
      Trixi.set_node_vars!(element_cache.F, flux2, equations, dg, 2, i, j, element)
      Trixi.set_node_vars!(f, flux1, equations, dg, i, j)
      Trixi.set_node_vars!(g, flux2, equations, dg, i, j)

      Trixi.set_node_vars!(Ftilde, cv_flux1, equations, dg, i, j)
      Trixi.set_node_vars!(ftilde, cv_flux1, equations, dg, i, j)
      for ii in eachnode(dg)
         # ut              += -lam * D * f for each variable
         # i.e.,  ut[ii,j] += -lam * Dm[ii,i] f[i,j] (sum over i)
         Trixi.multiply_add_to_node_vars!(ut, -dt * derivative_matrix[ii, i], cv_flux1,
            equations, dg, ii, j)
      end

      Trixi.set_node_vars!(Gtilde, cv_flux2, equations, dg, i, j)
      Trixi.set_node_vars!(gtilde, cv_flux2, equations, dg, i, j)
      for jj in eachnode(dg)
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(ut, -dt * derivative_matrix[jj, j], cv_flux2, equations, dg, i, jj)
      end

      Trixi.set_node_vars!(u_np1, u_node, equations, dg, i, j)
      Trixi.set_node_vars!(u_np1_low, u_node, equations, dg, i, j)

      Trixi.set_node_vars!(um, u_node, equations, dg, i, j)
      Trixi.set_node_vars!(up, u_node, equations, dg, i, j)
      Trixi.set_node_vars!(umm, u_node, equations, dg, i, j)
      Trixi.set_node_vars!(upp, u_node, equations, dg, i, j)
      Trixi.set_node_vars!(U, u_node, equations, dg, i, j)
   end
   # Scale ut
   for j in eachnode(dg), i in eachnode(dg)
      inv_jacobian = inverse_jacobian[i, j, element]
      for v in eachvariable(equations)
         ut[v, i, j] *= inv_jacobian 
      end
   end

   # Add source term contribution to ut and some to S
   for j in eachnode(dg), i in eachnode(dg)
      # Add source term contribution to ut
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      s_node = calc_source(u_node, x, t, source_terms, equations, dg, cache)
      Trixi.set_node_vars!(S, s_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(ut, dt, s_node, equations, dg, i, j) # has no jacobian factor
   end

   for j in eachnode(dg), i in eachnode(dg)
      ut_node = Trixi.get_node_vars(ut, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(U, 0.5, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(up, 1.0, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(um, -1.0, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(umm, -2.0, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(upp, 2.0, ut_node, equations, dg, i, j)

      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      @views adjust!(equations, up[:, i, j], u_node, dg)
      @views adjust!(equations, um[:, i, j], u_node, dg)
      @views adjust!(equations, upp[:, i, j], u_node, dg)
      @views adjust!(equations, umm[:, i, j], u_node, dg)
      
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)
      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
      fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
      fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
      fmm, gmm, cv_fmm, cv_gmm = contravariant_flux(umm_node, Ja, equations)
      fpp, gpp, cv_fpp, cv_gpp = contravariant_flux(upp_node, Ja, equations)

      f_t = 1.0 / 12.0 * (-fpp + 8.0 * fp - 8.0 * fm + fmm)
      g_t = 1.0 / 12.0 * (-gpp + 8.0 * gp - 8.0 * gm + gmm)
      ftilde_t = 1.0 / 12.0 * (-cv_fpp + 8.0 * cv_fp - 8.0 * cv_fm + cv_fmm)
      gtilde_t = 1.0 / 12.0 * (-cv_gpp + 8.0 * cv_gp - 8.0 * cv_gm + cv_gmm)

      Trixi.multiply_add_to_node_vars!(element_cache.F, 0.5, f_t, equations, dg, 1, i, j, element)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 0.5, g_t, equations, dg, 2, i, j, element)
      Trixi.multiply_add_to_node_vars!(Ftilde, 0.5, ftilde_t, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(Gtilde, 0.5, gtilde_t, equations, dg, i, j)
      for ii in eachnode(dg)
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)
         Trixi.multiply_add_to_node_vars!(utt, -dt * derivative_matrix[ii, i], ftilde_t, equations, dg, ii, j)
      end

      for jj in eachnode(dg)
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(utt, -dt * derivative_matrix[jj, j], gtilde_t, equations, dg, i, jj)
      end
   end

   # Apply Jacobian to utt
   for j in eachnode(dg), i in eachnode(dg)
      inv_jacobian = inverse_jacobian[i, j, element]
      for v in eachvariable(equations)
         utt[v, i, j] *= inv_jacobian
      end
   end

   # Add source term contribution to utt and some to S
   for j in eachnode(dg), i in eachnode(dg)
      # Add source term contribution to ut
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      st = calc_source_t_N34(u_node, up_node, upp_node, um_node, umm_node,
         x, t, dt, source_terms,
         equations, dg, cache)
      Trixi.multiply_add_to_node_vars!(S, 0.5, st, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(utt, dt, st, equations, dg, i, j) # has no jacobian factor
   end

   up_old .= up
   um_old .= um
   upp_old .= upp
   umm_old .= umm

   for j in eachnode(dg), i in eachnode(dg)
      utt_node = Trixi.get_node_vars(utt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(U, 1.0 / 6.0, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(up, 0.5, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(um, 0.5, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(upp, 2.0, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(umm, 2.0, utt_node, equations, dg, i, j)

      up_old_node = Trixi.get_node_vars(up_old, equations, dg, i, j)
      um_old_node = Trixi.get_node_vars(um_old, equations, dg, i, j)
      upp_old_node = Trixi.get_node_vars(upp_old, equations, dg, i, j)
      umm_old_node = Trixi.get_node_vars(umm_old, equations, dg, i, j)
      @views adjust!(equations, up[:, i, j], up_old_node, dg)
      @views adjust!(equations, um[:, i, j], um_old_node, dg)
      @views adjust!(equations, upp[:, i, j], upp_old_node, dg)
      @views adjust!(equations, umm[:, i, j], umm_old_node, dg)

      f_node, g_node = Trixi.get_node_vars(f, equations, dg, i, j), Trixi.get_node_vars(g, equations, dg, i, j)
      ftilde_node = Trixi.get_node_vars(ftilde, equations, dg, i, j)
      gtilde_node = Trixi.get_node_vars(gtilde, equations, dg, i, j)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
      fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
      fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
      f_tt, g_tt = fp - 2.0 * f_node + fm, gp - 2.0 * g_node + gm
      ftilde_tt, gtilde_tt = cv_fp - 2.0 * ftilde_node + cv_fm, cv_gp - 2.0 * gtilde_node + cv_gm

      Trixi.multiply_add_to_node_vars!(Ftilde, 1.0 / 6.0, ftilde_tt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 6.0, f_tt, equations, dg, 1, i, j, element)
      Trixi.multiply_add_to_node_vars!(Gtilde, 1.0 / 6.0, gtilde_tt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 6.0, g_tt, equations, dg, 2, i, j, element)

      for ii in eachnode(dg)
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)
         Trixi.multiply_add_to_node_vars!(uttt, -dt * derivative_matrix[ii, i], ftilde_tt, equations, dg, ii, j)
      end

      for jj in eachnode(dg)
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(uttt, -dt * derivative_matrix[jj, j], gtilde_tt, equations, dg, i, jj)
      end
   end

   # Apply Jacobian to uttt
   for j in eachnode(dg), i in eachnode(dg)
      inv_jacobian = inverse_jacobian[i, j, element]
      for v in eachvariable(equations)
         uttt[v, i, j] *= inv_jacobian
      end
   end

   # Add source term contribution to uttt and some to S
   for j in eachnode(dg), i in eachnode(dg)
      # Add source term contribution to ut
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      stt = calc_source_tt_N23(u_node, up_node, um_node, x, t, dt, source_terms,
         equations, dg, cache)
      Trixi.multiply_add_to_node_vars!(S, 1.0 / 6.0, stt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(uttt, dt, stt, equations, dg, i, j) # has no jacobian factor
   end

   up_old .= up
   um_old .= um
   upp_old .= upp
   umm_old .= umm

   for j in eachnode(dg), i in eachnode(dg)
      uttt_node = Trixi.get_node_vars(uttt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(U, 1.0 / 24.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(um, -1.0 / 6.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(up, 1.0 / 6.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(umm, -4.0 / 3.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(upp, 4.0 / 3.0, uttt_node, equations, dg, i, j)

      up_old_node = Trixi.get_node_vars(up_old, equations, dg, i, j)
      um_old_node = Trixi.get_node_vars(um_old, equations, dg, i, j)
      upp_old_node = Trixi.get_node_vars(upp_old, equations, dg, i, j)
      umm_old_node = Trixi.get_node_vars(umm_old, equations, dg, i, j)
      @views adjust!(equations, up[:, i, j], up_old_node, dg)
      @views adjust!(equations, um[:, i, j], um_old_node, dg)
      @views adjust!(equations, upp[:, i, j], upp_old_node, dg)
      @views adjust!(equations, umm[:, i, j], umm_old_node, dg)

      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)

      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)

      fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
      fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
      fmm, gmm, cv_fmm, cv_gmm = contravariant_flux(umm_node, Ja, equations)
      fpp, gpp, cv_fpp, cv_gpp = contravariant_flux(upp_node, Ja, equations)
      fttt = 0.5 * (fpp - 2.0 * fp + 2.0 * fm - fmm)
      ftilde_ttt = 0.5 * (cv_fpp - 2.0 * cv_fp + 2.0 * cv_fm - cv_fmm)

      # Updating u_np1_low here
      F_ = Trixi.get_node_vars(Ftilde, equations, dg, i, j)
      G_ = Trixi.get_node_vars(Gtilde, equations, dg, i, j)

      for ii in eachnode(dg)
         inv_jacobian = inverse_jacobian[ii, j, element]
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
         Trixi.multiply_add_to_node_vars!(u_np1_low, -dt * inv_jacobian * derivative_matrix[ii, i],
            F_, equations, dg, ii, j)
      end

      for jj in eachnode(dg)
         inv_jacobian = inverse_jacobian[i, jj, element]
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(u_np1_low, -dt * inv_jacobian * derivative_matrix[jj, j],
            G_, equations, dg, i, jj)
      end


      # TODO - Check the source term contribution
      S_node = Trixi.get_node_vars(S, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(u_np1_low, 1.0, S_node, equations, dg, i, j)
      # UPDATING u_np1_low ENDS!!!

      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 24.0, fttt, equations, dg, 1, i, j, element)
      Trixi.multiply_add_to_node_vars!(Ftilde, 1.0 / 24.0, ftilde_ttt, equations, dg, i, j)
      gttt = 0.5 * (gpp - 2.0 * gp + 2.0 * gm - gmm)
      gtilde_ttt = 0.5 * (cv_gpp - 2.0 * cv_gp + 2.0 * cv_gm - cv_gmm)
      multiply_add_to_node_vars!(element_cache.F, 1.0 / 24.0, gttt, equations, dg, 2, i, j, element)
      multiply_add_to_node_vars!(Gtilde, 1.0 / 24.0, gtilde_ttt, equations, dg, i, j)

      Ftilde_node = get_node_vars(Ftilde, equations, dg, i, j)
      Gtilde_node = get_node_vars(Gtilde, equations, dg, i, j)
      for ii in eachnode(dg)
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
         multiply_add_to_node_vars!(du, alpha * derivative_dhat[ii, i], Ftilde_node, equations, dg, ii, j, element)

         multiply_add_to_node_vars!(u_np1, -dt * inv_jacobian * derivative_matrix[ii, i],
            Ftilde_node, equations, dg, ii, j)
      end
      for jj in eachnode(dg)
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         multiply_add_to_node_vars!(du, alpha * derivative_dhat[jj, j], Gtilde_node, equations, dg, i, jj, element)

         multiply_add_to_node_vars!(u_np1, -dt * inv_jacobian * derivative_matrix[jj, j],
            Gtilde_node, equations, dg, i, jj)
      end

      u_node = get_node_vars(u, equations, dg, i, j, element)
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      sttt = calc_source_ttt_N34(u_node, up_node, um_node, upp_node, umm_node,
         x, t, dt, source_terms,
         equations, dg, cache)
      multiply_add_to_node_vars!(S, 1.0 / 24.0, sttt, equations, dg, i, j)

      # TODO - update to v1.8 and call with @inline
      # Give u1_ or U depending on dissipation model
      U_node = get_node_vars(U, equations, dg, i, j)

      # Ub = UT * V
      # Ub[j] += ∑_i UT[j,i] * V[i] = ∑_i U[i,j] * V[i]
      set_node_vars!(element_cache.U, U_node, equations, dg, i, j, element)

      S_node = get_node_vars(S, equations, dg, i, j)
      inv_jacobian = inverse_jacobian[i, j, element]
      multiply_add_to_node_vars!(du, -1.0 / inv_jacobian, S_node, equations, dg,
         i, j, element)
      multiply_add_to_node_vars!(u_np1, 1.0, S_node, equations, dg, i, j)
   end

   @unpack temporal_errors = cache
   @unpack abstol, reltol = tolerances
   temporal_errors[element] = zero(dt)
   for j in eachnode(dg), i in eachnode(dg)
      u_np1_node = Trixi.get_node_vars(u_np1, equations, dg, i, j)
      u_np1_low_node = Trixi.get_node_vars(u_np1_low, equations, dg, i, j)
      for v in eachvariable(equations)
         temporal_errors[element] += (
            (u_np1_node[v] - u_np1_low_node[v])
            /
            (abstol + reltol * max(abs(u_np1_node[v]), abs(u_np1_low_node[v])))
         )^2
      end
   end

   return nothing
end

function lw_volume_kernel_4!(du, u, t, dt, tolerances,
                                 element,
                                 mesh::Union{StructuredMesh{2}, UnstructuredMesh2D,
                                             P4estMesh{2}},
                                 nonconservative_terms::False, source_terms, equations::RHDEquations2D,
                                 dg::DGSEM{<:Any, <:Any, <:Any,
                                           Union{TrixiLW.VolumeIntegralFR{TrixiLW.LW},
                                                 TrixiLW.VolumeIntegralFRShockCapturing{TrixiLW.LW,
                                                                                <:Any}}},
                                 cache,
                                 alpha = true)

   # true * [some floating point value] == [exactly the same floating point value]
   # This can (hopefully) be optimized away due to constant propagation.
   @unpack derivative_dhat, derivative_matrix = dg.basis
   @unpack contravariant_vectors, inverse_jacobian, node_coordinates = cache.elements
   @unpack lw_res_cache, element_cache = cache
   @unpack cell_arrays = lw_res_cache
   @unpack elements = cache # To access cache.U and cache.F
   refresh!(arr) = fill!(arr, zero(eltype(u)))
   id = Threads.threadid()
   f, g, ftilde, gtilde, Ftilde, Gtilde, ut, utt, uttt, utttt, U,
   up, um, upp, umm, S, u_np1, u_np1_low = cell_arrays[id]
   refresh!.((ut, utt, uttt, utttt))
   u_element = @view u[:,:,:,element]
   @.. begin
   u_np1     = u_element
   u_np1_low = u_element
   um        = u_element
   up        = u_element
   umm       = u_element
   upp       = u_element
   U         = u_element
   end

    scaling_cache = create_scaling_cache(equations, 4)
    @unpack scaling_arrays = scaling_cache
    um_old, up_old, umm_old, upp_old = scaling_arrays[id]

   for j in eachnode(dg), i in eachnode(dg)
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)

      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)

      flux1, flux2, cv_flux1, cv_flux2 = contravariant_flux(u_node, Ja, equations)

      Trixi.set_node_vars!(element_cache.F, flux1, equations, dg, 1, i, j, element)
      Trixi.set_node_vars!(element_cache.F, flux2, equations, dg, 2, i, j, element)
      Trixi.set_node_vars!(f, flux1, equations, dg, i, j)
      Trixi.set_node_vars!(g, flux2, equations, dg, i, j)

      Trixi.set_node_vars!(Ftilde, cv_flux1, equations, dg, i, j)
      Trixi.set_node_vars!(ftilde, cv_flux1, equations, dg, i, j)
      for ii in eachnode(dg)
         # ut              += -lam * D * f for each variable
         # i.e.,  ut[ii,j] += -lam * Dm[ii,i] f[i,j] (sum over i)
         Trixi.multiply_add_to_node_vars!(ut, -dt * derivative_matrix[ii, i], cv_flux1, equations, dg, ii, j)
      end

      Trixi.set_node_vars!(Gtilde, cv_flux2, equations, dg, i, j)
      Trixi.set_node_vars!(gtilde, cv_flux2, equations, dg, i, j)
      for jj in eachnode(dg)
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(ut, -dt * derivative_matrix[jj, j], cv_flux2, equations, dg, i, jj)
      end
   end
   # Scale ut
   for j in eachnode(dg), i in eachnode(dg)
      inv_jacobian = inverse_jacobian[i, j, element]
      for v in eachvariable(equations)
         ut[v, i, j] *= inv_jacobian
      end
   end

   # Add source term contribution to ut and some to S
   for j in eachnode(dg), i in eachnode(dg)
      # Add source term contribution to ut
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      s_node = calc_source(u_node, x, t, source_terms, equations, dg, cache)
      Trixi.set_node_vars!(S, s_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(ut, dt, s_node, equations, dg, i, j) # has no jacobian factor
   end

   for j in eachnode(dg), i in eachnode(dg)
      ut_node = Trixi.get_node_vars(ut, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(U, 0.5, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(up, 1.0, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(um, -1.0, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(umm, -2.0, ut_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(upp, 2.0, ut_node, equations, dg, i, j)

      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      @views adjust!(equations, up[:, i, j], u_node, dg)
      @views adjust!(equations, um[:, i, j], u_node, dg)
      @views adjust!(equations, upp[:, i, j], u_node, dg)
      @views adjust!(equations, umm[:, i, j], u_node, dg)

      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)
      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
      fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
      fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
      fmm, gmm, cv_fmm, cv_gmm = contravariant_flux(umm_node, Ja, equations)
      fpp, gpp, cv_fpp, cv_gpp = contravariant_flux(upp_node, Ja, equations)

      f_t = 1.0 / 12.0 * (-fpp + 8.0 * fp - 8.0 * fm + fmm)
      g_t = 1.0 / 12.0 * (-gpp + 8.0 * gp - 8.0 * gm + gmm)
      ftilde_t = 1.0 / 12.0 * (-cv_fpp + 8.0 * cv_fp - 8.0 * cv_fm + cv_fmm)
      gtilde_t = 1.0 / 12.0 * (-cv_gpp + 8.0 * cv_gp - 8.0 * cv_gm + cv_gmm)

      Trixi.multiply_add_to_node_vars!(element_cache.F, 0.5, f_t, equations, dg, 1, i, j, element)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 0.5, g_t, equations, dg, 2, i, j, element)
      Trixi.multiply_add_to_node_vars!(Ftilde, 0.5, ftilde_t, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(Gtilde, 0.5, gtilde_t, equations, dg, i, j)
      for ii in eachnode(dg)
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)
         Trixi.multiply_add_to_node_vars!(utt, -dt * derivative_matrix[ii, i], ftilde_t, equations, dg, ii, j)
      end
      for jj in eachnode(dg)
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(utt, -dt * derivative_matrix[jj, j], gtilde_t, equations, dg, i, jj)
      end
   end

   # Apply Jacobian to utt
   for j in eachnode(dg), i in eachnode(dg)
      inv_jacobian = inverse_jacobian[i, j, element]
      for v in eachvariable(equations)
         utt[v, i, j] *= inv_jacobian
      end
   end

   # Add source term contribution to utt and some to S
   for j in eachnode(dg), i in eachnode(dg)
      # Add source term contribution to ut
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      st = calc_source_t_N34(u_node, up_node, upp_node, um_node, umm_node,
         x, t, dt, source_terms,
         equations, dg, cache)
      Trixi.multiply_add_to_node_vars!(S, 0.5, st, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(utt, dt, st, equations, dg, i, j) # has no jacobian factor
   end

   up_old .= up
   um_old .= um
   upp_old .= upp
   umm_old .= umm

   for j in eachnode(dg), i in eachnode(dg)
      utt_node = Trixi.get_node_vars(utt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(U, 1.0 / 6.0, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(up, 0.5, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(um, 0.5, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(upp, 2.0, utt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(umm, 2.0, utt_node, equations, dg, i, j)

      up_old_node = Trixi.get_node_vars(up_old, equations, dg, i, j)
      um_old_node = Trixi.get_node_vars(um_old, equations, dg, i, j)
      upp_old_node = Trixi.get_node_vars(upp_old, equations, dg, i, j)
      umm_old_node = Trixi.get_node_vars(umm_old, equations, dg, i, j)
      @views adjust!(equations, up[:, i, j], up_old_node, dg)
      @views adjust!(equations, um[:, i, j], um_old_node, dg)
      @views adjust!(equations, upp[:, i, j], upp_old_node, dg)
      @views adjust!(equations, umm[:, i, j], umm_old_node, dg)

      f_node, g_node = Trixi.get_node_vars(f, equations, dg, i, j), Trixi.get_node_vars(g, equations, dg, i, j)
      ftilde_node = Trixi.get_node_vars(ftilde, equations, dg, i, j)
      gtilde_node = Trixi.get_node_vars(gtilde, equations, dg, i, j)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)
      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
      fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
      fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
      fmm, gmm, cv_fmm, cv_gmm = contravariant_flux(umm_node, Ja, equations)
      fpp, gpp, cv_fpp, cv_gpp = contravariant_flux(upp_node, Ja, equations)
      f_tt = (1.0 / 12.0) * (-fpp + 16.0 * fp - 30.0 * f_node + 16.0 * fm - fmm)
      g_tt = (1.0 / 12.0) * (-gpp + 16.0 * gp - 30.0 * g_node + 16.0 * gm - gmm)
      ftilde_tt = (1.0 / 12.0) * (-cv_fpp + 16.0 * cv_fp - 30.0 * ftilde_node + 16.0 * cv_fm - cv_fmm)
      gtilde_tt = (1.0 / 12.0) * (-cv_gpp + 16.0 * cv_gp - 30.0 * gtilde_node + 16.0 * cv_gm - cv_gmm)

      Trixi.multiply_add_to_node_vars!(Ftilde, 1.0 / 6.0, ftilde_tt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 6.0, f_tt, equations, dg, 1, i, j, element)
      Trixi.multiply_add_to_node_vars!(Gtilde, 1.0 / 6.0, gtilde_tt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 6.0, g_tt, equations, dg, 2, i, j,
                                       element)

      for ii in eachnode(dg)
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)
         Trixi.multiply_add_to_node_vars!(uttt, -dt * derivative_matrix[ii, i], ftilde_tt,
                                          equations, dg, ii, j)
      end

      for jj in eachnode(dg)
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(uttt, -dt * derivative_matrix[jj, j], gtilde_tt,
                                          equations, dg, i, jj)
      end
   end

   # Apply Jacobian to uttt
   for j in eachnode(dg), i in eachnode(dg)
      inv_jacobian = inverse_jacobian[i, j, element]
      for v in eachvariable(equations)
         uttt[v, i, j] *= inv_jacobian
      end
   end

   # Add source term contribution to uttt and some to S
   for j in eachnode(dg), i in eachnode(dg)
      # Add source term contribution to ut
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)

      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      stt = calc_source_tt_N4(u_node, up_node, upp_node, um_node, umm_node, x, t, dt, source_terms,
         equations, dg, cache)
      Trixi.multiply_add_to_node_vars!(S, 1.0 / 6.0, stt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(uttt, dt, stt, equations, dg, i, j) # has no jacobian factor
   end

   up_old .= up
   um_old .= um
   upp_old .= upp
   umm_old .= umm

   for j in eachnode(dg), i in eachnode(dg)
      uttt_node = Trixi.get_node_vars(uttt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(U, 1.0 / 24.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(um, -1.0 / 6.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(up, 1.0 / 6.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(umm, -4.0 / 3.0, uttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(upp, 4.0 / 3.0, uttt_node, equations, dg, i, j)

      up_old_node = Trixi.get_node_vars(up_old, equations, dg, i, j)
      um_old_node = Trixi.get_node_vars(um_old, equations, dg, i, j)
      upp_old_node = Trixi.get_node_vars(upp_old, equations, dg, i, j)
      umm_old_node = Trixi.get_node_vars(umm_old, equations, dg, i, j)
      @views adjust!(equations, up[:, i, j], up_old_node, dg)
      @views adjust!(equations, um[:, i, j], um_old_node, dg)
      @views adjust!(equations, upp[:, i, j], upp_old_node, dg)
      @views adjust!(equations, umm[:, i, j], umm_old_node, dg)

      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)

      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)

      fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
      fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
      fmm, gmm, cv_fmm, cv_gmm = contravariant_flux(umm_node, Ja, equations)
      fpp, gpp, cv_fpp, cv_gpp = contravariant_flux(upp_node, Ja, equations)
      fttt = 0.5 * (fpp - 2.0 * fp + 2.0 * fm - fmm)
      ftilde_ttt = 0.5 * (cv_fpp - 2.0 * cv_fp + 2.0 * cv_fm - cv_fmm)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 24.0, fttt, equations, dg, 1, i, j, element)
      Trixi.multiply_add_to_node_vars!(Ftilde, 1.0 / 24.0, ftilde_ttt, equations, dg, i, j)
      gttt = 0.5 * (gpp - 2.0 * gp + 2.0 * gm - gmm)
      gtilde_ttt = 0.5 * (cv_gpp - 2.0 * cv_gp + 2.0 * cv_gm - cv_gmm)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 24.0, gttt, equations, dg, 2, i, j, element)
      Trixi.multiply_add_to_node_vars!(Gtilde, 1.0 / 24.0, gtilde_ttt, equations, dg, i, j)

      for ii in eachnode(dg)
         # ut              += -lam * D * ft for each variable
         # i.e.,  ut[ii,j] += -lam * Dm[ii,i] ft[i,j] (sum over i)
         Trixi.multiply_add_to_node_vars!(utttt, -dt * derivative_matrix[ii, i], fttt, equations, dg, ii, j)
      end
      for jj in eachnode(dg)
         # C += -lam*gt*Dm' for each variable
         # C[i,jj] += -lam*gt[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(utttt, -dt * derivative_matrix[jj, j], gttt, equations, dg, i, jj)
      end
   end

   # Apply jacobian on utttt
   for j in eachnode(dg), i in eachnode(dg)
      inv_jacobian = inverse_jacobian[i, j, element]
      for v in eachvariable(equations)
         utttt[v, i, j] *= inv_jacobian
      end
   end

   # Add source term contribution to utttt and some to S
   for j in eachnode(dg), i in eachnode(dg)
      # Add source term contribution to ut
      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      sttt = calc_source_ttt_N34(u_node, up_node, upp_node, um_node, umm_node,
         x, t, dt, source_terms,
         equations, dg, cache)
      Trixi.multiply_add_to_node_vars!(S, 1.0 / 24.0, sttt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(utttt, dt, sttt, equations, dg, i, j) # has no jacobian factor
   end

   up_old .= up
   um_old .= um
   upp_old .= upp
   umm_old .= umm

   for j in eachnode(dg), i in eachnode(dg)
      utttt_node = Trixi.get_node_vars(utttt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(U, 1.0 / 120.0, utttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(um, 1.0 / 24.0, utttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(up, 1.0 / 24.0, utttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(umm, 2.0 / 3.0, utttt_node, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(upp, 2.0 / 3.0, utttt_node, equations, dg, i, j)

      up_old_node = Trixi.get_node_vars(up_old, equations, dg, i, j)
      um_old_node = Trixi.get_node_vars(um_old, equations, dg, i, j)
      upp_old_node = Trixi.get_node_vars(upp_old, equations, dg, i, j)
      umm_old_node = Trixi.get_node_vars(umm_old, equations, dg, i, j)
      @views adjust!(equations, up[:, i, j], up_old_node, dg)
      @views adjust!(equations, um[:, i, j], um_old_node, dg)
      @views adjust!(equations, upp[:, i, j], upp_old_node, dg)
      @views adjust!(equations, umm[:, i, j], umm_old_node, dg)

      f_node = Trixi.get_node_vars(f, equations, dg, i, j)
      g_node = Trixi.get_node_vars(g, equations, dg, i, j)
      ftilde_node = Trixi.get_node_vars(ftilde, equations, dg, i, j)
      gtilde_node = Trixi.get_node_vars(gtilde, equations, dg, i, j)
      um_node = Trixi.get_node_vars(um, equations, dg, i, j)
      up_node = Trixi.get_node_vars(up, equations, dg, i, j)
      umm_node = Trixi.get_node_vars(umm, equations, dg, i, j)
      upp_node = Trixi.get_node_vars(upp, equations, dg, i, j)
      Ja = get_contravariant_matrix(contravariant_vectors, i, j, element)
      fm, gm, cv_fm, cv_gm = contravariant_flux(um_node, Ja, equations)
      fp, gp, cv_fp, cv_gp = contravariant_flux(up_node, Ja, equations)
      fmm, gmm, cv_fmm, cv_gmm = contravariant_flux(umm_node, Ja, equations)
      fpp, gpp, cv_fpp, cv_gpp = contravariant_flux(upp_node, Ja, equations)

      ftttt = 0.5 * (fpp - 4.0 * fp + 6.0 * f_node - 4.0 * fm + fmm)
      gtttt = 0.5 * (gpp - 4.0 * gp + 6.0 * g_node - 4.0 * gm + gmm)
      ftilde_tttt = 0.5 * (cv_fpp - 4.0 * cv_fp + 6.0 * ftilde_node - 4.0 * cv_fm + cv_fmm)
      gtilde_tttt = 0.5 * (cv_gpp - 4.0 * cv_gp + 6.0 * gtilde_node - 4.0 * cv_gm + cv_gmm)

      # Updating u_np1_low here
      F_ = Trixi.get_node_vars(Ftilde, equations, dg, i, j)
      G_ = Trixi.get_node_vars(Gtilde, equations, dg, i, j)

      for ii in eachnode(dg)
         inv_jacobian = inverse_jacobian[ii, j, element]
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
         Trixi.multiply_add_to_node_vars!(u_np1_low, -dt * inv_jacobian * derivative_matrix[ii, i],
            F_, equations, dg, ii, j)
      end

      for jj in eachnode(dg)
         inv_jacobian = inverse_jacobian[i, jj, element]
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(u_np1_low, -dt * inv_jacobian * derivative_matrix[jj, j],
            G_, equations, dg, i, jj)
      end

      # TODO - Check the source term contribution
      S_node = Trixi.get_node_vars(S, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(u_np1_low, 1.0, S_node, equations, dg, i, j)

      # UPDATING u_np1_low ENDS!!!

      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 120.0, ftttt, equations, dg, 1, i, j, element)
      Trixi.multiply_add_to_node_vars!(element_cache.F, 1.0 / 120.0, gtttt, equations, dg, 2, i, j, element)
      Trixi.multiply_add_to_node_vars!(Ftilde, 1.0 / 120.0, ftilde_tttt, equations, dg, i, j)
      Trixi.multiply_add_to_node_vars!(Gtilde, 1.0 / 120.0, gtilde_tttt, equations, dg, i, j)

      Ftilde_node = Trixi.get_node_vars(Ftilde, equations, dg, i, j)
      Gtilde_node = Trixi.get_node_vars(Gtilde, equations, dg, i, j)
      for ii in eachnode(dg)
         inv_jacobian = inverse_jacobian[ii, j, element]
         # res              += -lam * D * F for each variable
         # i.e.,  res[ii,j] += -lam * Dm[ii,i] F[i,j] (sum over i)U_node
         Trixi.multiply_add_to_node_vars!(du, alpha * derivative_dhat[ii, i], Ftilde_node,
            equations, dg, ii, j, element)

         Trixi.multiply_add_to_node_vars!(u_np1, -dt * inv_jacobian * derivative_matrix[ii, i],
            Ftilde_node, equations, dg, ii, j)
      end

      for jj in eachnode(dg)
         inv_jacobian = inverse_jacobian[i, jj, element]
         # C += -lam*g*Dm' for each variable
         # C[i,jj] += -lam*g[i,j]*Dm[jj,j] (sum over j)
         Trixi.multiply_add_to_node_vars!(du, alpha * derivative_dhat[jj, j], Gtilde_node,
            equations, dg, i, jj, element)

         Trixi.multiply_add_to_node_vars!(u_np1, -dt * inv_jacobian * derivative_matrix[jj, j],
            Gtilde_node, equations, dg, i, jj)
      end

      # TODO - Add source term contribution to u_np1, u_np1_low too

      u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      x = get_node_coords(node_coordinates, equations, dg, i, j, element)
      stttt = calc_source_tttt_N4(u_node, up_node, um_node, upp_node, umm_node,
         x, t, dt, source_terms, equations, dg, cache)
      Trixi.multiply_add_to_node_vars!(S, 1.0 / 120.0, stttt, equations, dg, i, j)

      # TODO - update to v1.8 and call with @inline
      # Give u1_ or U depending on dissipation model
      U_node = Trixi.get_node_vars(U, equations, dg, i, j)

      # Ub = UT * V
      # Ub[j] += ∑_i UT[j,i] * V[i] = ∑_i U[i,j] * V[i]
      Trixi.set_node_vars!(element_cache.U, U_node, equations, dg, i, j, element)

      S_node = Trixi.get_node_vars(S, equations, dg, i, j)
      inv_jacobian = inverse_jacobian[i, j, element]
      Trixi.multiply_add_to_node_vars!(du, -1.0 / inv_jacobian, S_node, equations, dg,
         i, j, element)
      Trixi.multiply_add_to_node_vars!(u_np1, 1.0, S_node, equations, dg, i, j)
   end

   @unpack temporal_errors = cache
   @unpack abstol, reltol = tolerances
   temporal_errors[element] = zero(dt)
   for j in eachnode(dg), i in eachnode(dg)
      u_np1_node = Trixi.get_node_vars(u_np1, equations, dg, i, j)
      u_np1_low_node = Trixi.get_node_vars(u_np1_low, equations, dg, i, j)
      # u_node = Trixi.get_node_vars(u, equations, dg, i, j, element)
      for v in eachvariable(equations)
         temporal_errors[element] += (
            (u_np1_node[v] - u_np1_low_node[v])
            /
            (abstol + reltol * max(abs(u_np1_node[v]), abs(u_np1_low_node[v])))
         )^2
      end
   end

   return nothing
end