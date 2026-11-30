# -*- coding: utf-8 -*-
"""
Date: 11th October 2026
Author: Amit (asingh38@crimson.ua.edu, amitdravid@outlook.com)
Details: Non-linear small-strain plastic deformation modeling for plane-stress condition of 2D plate
    * small-strain kinematics     
    * rate-independent plasticity  
    * J2 (von Mises) yield function, isotropic hardening
    * PLANE STRESS    (thin plate, sigma_zz = 0)
    * implicit (backward-Euler) stress update = closest-point projection
    * implicit global solve = Newton-Raphson with the CONSISTENT (algorithmic) tangent
    * displacement control

Contents:
    * STEP 1  material point  : material, hardening_law, von_mises_stress, plane_stress_J2_update
    * STEP 2  mesh level      : precompute_geometry, assemble_global
    * STEP 3  global solve    : displacement_increment, NoConvergence
    * STEP 4  post-processing : gauss_extrapolation_matrix, nodal_average_from_gauss
    
Ref:1. Computational Inelasticity, by J.C. Simo, and T.J.R. Hughes, Springer
    2. Computational Methods for Plasticity, by E.S. Neto, D. Peric, and DJR Oven
    3. J. C. Simo and R. L. Taylor. A return mapping algorithm for plane stress elastoplasticity. 
    International Journal for Numerical Methods in Engineering, 22:649–670, 1986
    
Note: The J2 plane-stress update model was developed after disucssion with Claude 
"""
# Importing libraries
import numpy as np
from lib_linear_fem import B_matrix, gather_index, D_matrix

class NoConvergence(Exception):
    """Raised when a local (Gauss-point) or global (Newton-Raphson) iteration fails.
    The load-step loop catches it and retries with a smaller displacement increment."""
    pass

# =====================================================================================
# STEP 1 :  MATERIAL POINT  (everything that happens at ONE Gauss point)
# =====================================================================================
def material(E, nu, sigma_y0, H, hardening="voce", Q=120, b=10):
    """
    Collects all material parameters in one dictionary.

    E, nu      : elastic constants
    sigma_y0   : initial yield stress
    H          : linear hardening modulus  d(sigma_y)/d(ep_bar)   [Pa]
    hardening  : "linear"  ->  sigma_y = sigma_y0 + H*ep_bar
                 "voce"    ->  sigma_y = sigma_y0 + Q*(1-exp(-b*ep_bar)) + H*ep_bar   (saturating hardening)
    The plane-stress elastic matrix is taken from the SAME D_matrix() used in the linear code.
    """
    C = D_matrix(E, nu, mode="plane_stress")
    return dict(E=E, nu=nu, sigma_y0=sigma_y0, H=H, hardening=hardening, Q=Q, b=b,
                C=C, C_inv=np.linalg.inv(C), n_state=4)

def hardening_law(ep_bar, mat):
    """Returns (current yield stress, hardening slope H = d sigma_y / d ep_bar)."""
    if mat["hardening"] == "linear":
        sigma_y = mat["sigma_y0"] + mat["H"] * ep_bar
        H = mat["H"]
    elif mat["hardening"] == "voce":
        e = np.exp(-mat["b"] * ep_bar)
        sigma_y = mat["sigma_y0"] + mat["Q"] * (1.0 - e) + mat["H"] * ep_bar
        H = mat["Q"] * mat["b"] * e + mat["H"]
    else:
        raise ValueError("hardening must be 'linear' or 'voce'")
    return sigma_y, H

##% Defining P-matrix: sigma_eq^2 = sigma^T P sigma; (von Mises in plane stress)
P_MATRIX = np.array([[ 1.0, -0.5, 0.0],
                     [-0.5,  1.0, 0.0],
                     [ 0.0,  0.0, 3.0]])

def von_mises_stress(sigma):
    """von Mises equivalent stress; works for one stress vector ([sxx,syy,sxy])"""
    sigma = np.asarray(sigma)
    von_mises_sigma = np.sqrt(sigma[..., 0]**2 - sigma[..., 0]*sigma[..., 1] + sigma[..., 1]**2 + 3.0*sigma[..., 2]**2)
    return von_mises_sigma

def plane_stress_J2_update(strain, state_n, mat, tol=1e-10, max_iter=30):
    """
    Approach: Stress update at ONE Gauss point  (backward Euler / closest-point projection).
    Ref:1. Computational Inelasticity, by J.C. Simo, and T.J.R. Hughes, Springer
        2. Computational Methods for Plasticity, by E.S. Neto, D. Peric, and DJR Oven
    #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    INPUT
        strain  : TOTAL strain at this Gauss point at the end of the increment, = B @ u_e   (3,)
        state_n : converged history from the PREVIOUS load step  [ep_xx, ep_yy, ep_gxy, ep_bar]
        mat     : dictionary from material()
    OUTPUT
        sigma     : stress at the end of the increment (3,)
        state_new : updated history (NOT yet committed - the caller commits it only after global convergence)
        C_alg     : consistent (algorithmic) tangent  d sigma / d strain   (3,3)
        plastic   : True if this point yielded during the increment

    IDEA
        1) ELASTIC PREDICTOR : freeze plastic flow, sigma_tr = C (strain - ep_n)
        2) YIELD CHECK       : f_tr = sigma_eq(sigma_tr) - sigma_y(ep_bar_n)
              f_tr <= 0  -> purely elastic, done.
        3) PLASTIC CORRECTOR : find stress sigma and plastic multiplier dlam such that
                  R1 = sigma - sigma_tr + dlam * C n(sigma) = 0      (flow rule, backward Euler)
                  R2 = sigma_eq(sigma) - sigma_y(ep_bar_n + dlam) = 0 (stay on the yield surface)
              with the flow direction  n = d sigma_eq / d sigma = P sigma / sigma_eq.
              Solved JOINTLY for (sigma, dlam) by Newton iteration (4 unknowns in plane stress).
        4) CONSISTENT TANGENT: exact derivative of the algorithm above. Using it in the global
           Newton-Raphson gives quadratic convergence.
    """
    C = mat["C"]
    ep_n = state_n[0:3]
    ep_bar_n = state_n[3]

    ##% 1. elastic predictor -----------------------------------------------------
    sigma_tr = C @ (strain - ep_n)

    ##% 2. yield check -------------------------------------------------------------
    sigma_y_n, _ = hardening_law(ep_bar_n, mat)
    f_tr = von_mises_stress(sigma_tr) - sigma_y_n
    if f_tr <= tol * sigma_y_n:                     
        return sigma_tr, state_n.copy(), C, False

    ##% 3. plastic corrector: Newton iteration on x = (sigma, dlam) -------------------
    sigma = sigma_tr.copy()
    dlam = 0.0
    sigma_scale = np.linalg.norm(sigma_tr)
    for it in range(max_iter):
        s_eq = von_mises_stress(sigma)
        n = (P_MATRIX @ sigma) / s_eq                  # flow direction
        sigma_y, H = hardening_law(ep_bar_n + dlam, mat)

        R1 = sigma - sigma_tr + dlam * (C @ n)         # (3,)
        R2 = s_eq - sigma_y                            # scalar
        if np.linalg.norm(R1) <= tol * sigma_scale and abs(R2) <= tol * sigma_y:
            break

        dn_dsigma = (P_MATRIX - np.outer(n, n)) / s_eq # derivative of the flow direction (3,3)
        J = np.zeros((4, 4))                           # Jacobian of (R1,R2) w.r.t. (sigma,dlam)
        J[0:3, 0:3] = np.eye(3) + dlam * (C @ dn_dsigma)
        J[0:3, 3] = C @ n
        J[3, 0:3] = n
        J[3, 3] = -H
        delta = np.linalg.solve(J, -np.concatenate([R1, [R2]]))
        sigma = sigma + delta[0:3]
        dlam = dlam + delta[3]
    else:
        raise NoConvergence("local return mapping did not converge (try a smaller increment)")

    # ---- updated history ------------------------------------------------------------
    s_eq = von_mises_stress(sigma)
    n = (P_MATRIX @ sigma) / s_eq
    ep_bar_new = ep_bar_n + dlam
    state_new = np.concatenate([ep_n + dlam * n, [ep_bar_new]])    # plastic strain += dlam * n

    ##% 4. consistent tangent -------------------------------------------------------
    _, H = hardening_law(ep_bar_new, mat)
    dn_dsigma = (P_MATRIX - np.outer(n, n)) / s_eq
    Xi = np.linalg.inv(mat["C_inv"] + dlam * dn_dsigma)
    Xn = Xi @ n
    C_alg = Xi - np.outer(Xn, Xn) / (H + n @ Xn)
    return sigma, state_new, C_alg, True

# =====================================================================================
# STEP 2 :  MESH LEVEL  (loop over elements and Gauss points, internal force + tangent)
# =====================================================================================
def precompute_geometry(elements, elem_cord, qp, W, nne, ndf, neq, thickness=1.0):
    """
    Small-strain theory => B-matrices and Jacobians never change during the analysis.

    elements : (nel,4) integer array, node numbers starting from 0
    Returns a dictionary:
        index : (nel, 8)        global DOF numbers of every element       (from gather_index)
        B     : (nel, ngp2, 3, 8)  strain-displacement matrix at every Gauss point
        wdetJ : (nel, ngp2)     quadrature weight * detJ * thickness
    """
    nel, ngp = len(elements), len(qp)
    ngp2 = ngp * ngp
    index = np.zeros((nel, nne * ndf), dtype=int)
    B_all = np.zeros((nel, ngp2, 3, nne * ndf))
    wdetJ = np.zeros((nel, ngp2))
    for el in range(nel):
        index[el] = gather_index(nne, ndf, elements[el])
        g = 0
        for ii in range(ngp):                 # same loop order as elemental_stiffness()
            for jj in range(ngp):
                detJ, B = B_matrix(qp[ii], qp[jj], elem_cord[el])
                B_all[el, g] = B
                wdetJ[el, g] = W[ii] * W[jj] * detJ * thickness
                g += 1
    return dict(index=index, B=B_all, wdetJ=wdetJ, nel=nel, ngp2=ngp2, neq=neq)


def assemble_global(U, geom, mat, state_n, material_update=plane_stress_J2_update):
    """
    For the CURRENT trial displacement vector U compute
        F_int : global internal force vector      F_int = sum_el  sum_gp  B^T sigma  w detJ
        K_T   : global consistent tangent matrix  K_T   = sum_el  sum_gp  B^T C_alg B w detJ
    In the LINEAR code you had  F_int = K U  with a constant D.  Now sigma comes from the
    stress-update routine (history dependent), so F_int is no longer K U.

    state_n : converged history (nel, ngp2, n_state). It is only READ here, never overwritten:
              trial states from unconverged iterations must not contaminate the history.
    Returns F_int, K_T, sigma_gp (nel,ngp2,3), strain_gp (nel,ngp2,3), state_trial, plastic (nel,ngp2) bool
    """
    nel, ngp2, neq = geom["nel"], geom["ngp2"], geom["neq"]
    F_int = np.zeros(neq)
    K_T = np.zeros((neq, neq))                      
    sigma_gp = np.zeros((nel, ngp2, 3))
    strain_gp = np.zeros((nel, ngp2, 3))
    state_trial = np.zeros_like(state_n)
    plastic = np.zeros((nel, ngp2), dtype=bool)

    for el in range(nel):
        idx = geom["index"][el]
        u_e = U[idx]
        Fe = np.zeros(len(idx))
        Ke = np.zeros((len(idx), len(idx)))
        for g in range(ngp2):
            B = geom["B"][el, g]
            w = geom["wdetJ"][el, g]
            strain = B @ u_e                                                    # strain at this Gauss point
            sigma, st_new, C_alg, is_pl = material_update(strain, state_n[el, g], mat)
            Fe += w * (B.T @ sigma)                                             # internal force
            Ke += w * (B.T @ C_alg @ B)                                         # tangent stiffness
            sigma_gp[el, g] = sigma
            strain_gp[el, g] = strain
            state_trial[el, g] = st_new
            plastic[el, g] = is_pl
        F_int[idx] += Fe
        K_T[np.ix_(idx, idx)] += Ke
    return F_int, K_T, sigma_gp, strain_gp, state_trial, plastic


# =====================================================================================
# STEP 3 :  GLOBAL SOLVE for ONE displacement increment  (Newton-Raphson)
# =====================================================================================
def displacement_increment(U_n, state_n, K_T_n, target_p, prescribed_df, free_df, geom, mat,
                    material_update=plane_stress_J2_update, tol=1e-6, max_iter=20):
    """
    Finds the equilibrium state at the end of one displacement increment.

    U_n        : converged displacement at the start of the increment
    state_n    : converged Gauss-point history at the start of the increment
    K_T_n      : consistent tangent at the converged state (returned by the previous increment)
    target_p   : NEW values of the prescribed DOFs (bottom clamp = 0, top y-DOFs = Uy_target)

    Equilibrium on the free DOFs (no external force on them):   R_f = F_ext,f - F_int,f = -F_int,f = 0

    (a) PREDICTOR  : the prescribed DOFs jump by dU_p = target_p - U_n[p].  The free DOFs are
                     moved with the tangent of the converged state:  K_ff du_f = - K_fp dU_p.
                    
    (b) CORRECTOR  : Newton iterations  K_ff du_f = R_f,  u_f += du_f,  prescribed DOFs stay fixed.
                     Convergence:  ||R_f|| <= tol * ||F_int||
                     
    Returns a dictionary with the converged U, history, Gauss-point fields, the tangent K_T,
    number of iterations and the residual history (useful to see quadratic convergence).
    Note: This section of code was developed after disucssion with Claude
    """
    U = U_n.copy()

    ##% 1. predictor
    dU_p = target_p - U_n[prescribed_df]
    K_ff = K_T_n[np.ix_(free_df, free_df)]
    K_fp = K_T_n[np.ix_(free_df, prescribed_df)]
    U[free_df] += np.linalg.solve(K_ff, -K_fp @ dU_p)
    U[prescribed_df] = target_p

    ##% 2. corrector
    res_hist = []
    for it in range(1, max_iter + 1):
        F_int, K_T, sigma_gp, strain_gp, state_trial, plastic = assemble_global(
            U, geom, mat, state_n, material_update)
        R_f = -F_int[free_df]
        ref = np.linalg.norm(F_int)
        ref = ref if ref > 0.0 else 1.0
        res = np.linalg.norm(R_f) / ref
        res_hist.append(res)
        if res <= tol:
            return dict(U=U, state=state_trial, sigma_gp=sigma_gp, strain_gp=strain_gp,
                        plastic=plastic, F_int=F_int, K_T=K_T, n_iter=it, res_hist=res_hist)
        U[free_df] += np.linalg.solve(K_T[np.ix_(free_df, free_df)], R_f)
    raise NoConvergence(f"Newton-Raphson did not converge in {max_iter} iterations "
                        f"(last relative residual {res_hist[-1]:.2e})")


# =====================================================================================
# STEP 4 :  POST-PROCESSING  (stress/strain/plastic strain at NODES)
# =====================================================================================
# Note: The stress depends on history, which exists ONLY at the Gauss points.
def gauss_extrapolation_matrix(qp):
    """
    (4,4) matrix E_ext : corner_values = E_ext @ gauss_values   (2x2 Gauss rule only)
    The 2x2 Gauss points are treated as the corners of a smaller square; the bilinear function through
    them is evaluated at the true corners (xi,eta = +-1), i.e. at +-sqrt(3) in the small square.
    """
    cord_parent = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    qm = np.max(np.abs(qp))
    gp_sign = [(np.sign(qp[ii]), np.sign(qp[jj])) for ii in range(len(qp)) for jj in range(len(qp))]
    E_ext = np.zeros((4, len(gp_sign)))
    for a, (xa, ea) in enumerate(cord_parent):
        for g, (sx, sy) in enumerate(gp_sign):
            E_ext[a, g] = 0.25 * (1 + sx * xa / qm) * (1 + sy * ea / qm)
    return E_ext


def nodal_average_from_gauss(field_gp, elements, E_ext, nnd):
    """
    field_gp : (nel, ngp2, ncomp) values at Gauss points (e.g. stress, strain, ep_bar)
    returns  : (nnd, ncomp) node values = average over the elements sharing each node
    """
    ncomp = field_gp.shape[2]
    node_sum = np.zeros((nnd, ncomp))
    node_cnt = np.zeros(nnd)
    for el in range(len(elements)):
        corner = E_ext @ field_gp[el]            # (4, ncomp) values at the element corners
        for a in range(4):
            node_sum[elements[el, a]] += corner[a]
            node_cnt[elements[el, a]] += 1
    return node_sum / node_cnt[:, None]
