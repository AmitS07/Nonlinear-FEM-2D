# -*- coding: utf-8 -*-
"""
Date: 5th October 2026
Author: Amit Singh, The University of Alabama, USA||amitdravid@outlook.com, asingh38@crimson.ua.edu
Description:1. Elastic-PLASTIC deformation of 2D sheet under tensile loading (displacement control mode),
            2. This script deals with material nonlinearity, Small-strain, rate-independent J2 (von Mises) plasticity with isotropic
                hardening, PLANE STRESS. 
            3. It solve with Implicit (backward-Euler) stress update, Newton-Raphson equilibrium iterations,
            4. All nonlinear functions are in "lib_nonlinear_fem.py".
            5. This code deals with 4-node rectangular elements are considered
  
Input: "elements_<nx>x<ny>.xlsx" file, which conatins node number of each elements
     "nodal_coordinates_<nx>x<ny>.xlsx" file which conatins coordinates of the nodes 
     "configuration.txt" file which contains details about the Material parameters,Boundary-Conditions, Applied displacement, and node of interest
"""
#%% Importing required Libaries/FUnction
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from lib_linear_fem import *
from lib_nonlinear_fem import *        
#%% Ploting requirment
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
#%% Section-0 Loading configuration file
# This file contains all the parameters required for FEM simulation
#Note: The variables used in the code should be edited in "configuration.txt" file on the specific line corresponding to that variable
with open("configuration.txt", "r") as f:
    config = []
    config_lines = {4, 6, 8, 10, 14, 16, 18, 20, 24}
    for line_number, line in enumerate(f, start=1):
        if line_number in config_lines:
            text = line.strip()
            if "." in text or "e" in text.lower():
                value = float(text)
            else:
                value = int(text)
            config.append(value)
#%% Section-1 Materials Parameters
## 1.1: Elastic properties
E = config[0] 
nu = config[1]
## 1.2: The D matrix (plane stress). Still needed for the elastic stiffness of Section-4
D = D_matrix(E, nu, mode="plane_stress")
## 1.3: Plasticity parameters (approximate Al 6061-T6). Move them to configuration.txt if you prefer.
sigma_y0 = config[2]        # initial yield stress [Pa]
H_hard = config[3]          # linear isotropic hardening modulus d(sigma_y)/d(ep_bar) [Pa]
mat = material(E, nu, sigma_y0, H_hard)    # hardening="linear". Saturating law: material(..., hardening="voce", Q=..., b=...)
n_state = mat["n_state"]                        # history variables per Gauss point: [ep_xx, ep_yy, ep_gxy, ep_bar]
## 1.4: Newton-Raphson controls
tol_NR = 1e-6           # convergence: ||R_free|| / ||F_int|| <= tol_NR
max_iter_NR = 20        # maximum Newton iterations per increment
max_cutbacks = 6        # an increment can be halved at most this many times before the run stops
#%% Section-2: Geometry and Guass points
## 2.1: Elements i.e. Connectivity matrix
#Note: Elements numbering shoud be start from 1
nx, ny = config[4], config[5]     
elements = pd.read_excel(f"elements_{nx}x{ny}.xlsx", header =None)
elements -= 1 # This is to make sure elements index from 0  not from 1

## 2.2: Node position
nodecords = pd.read_excel(f"nodal_coordinates_{nx}x{ny}.xlsx", header =None)
nel = elements.shape[0] # Number of elements
nnd = nodecords.shape[0] # number of nodes

## 2.3: Plate
plate_thickness = 1
plate_width  = nodecords[0].max() - nodecords[0].min()   # x-extent
plate_height = nodecords[1].max() - nodecords[1].min()   # y-extent
cross_section_area = plate_width * plate_thickness

## 2.4: Elements coordinates and mesh plot
elem_cord = []
for ii in range(nel):
    elm = elements.loc[ii]
    # print(ii)
    node1 =  nodecords.loc[elm[0]]
    node2 =  nodecords.loc[elm[1]]
    node3 =  nodecords.loc[elm[2]]
    node4 =  nodecords.loc[elm[3]]
    elem_cord.append(np.vstack([node1, node2, node3, node4])) # just to save element cord
    
## 2.5: Guass Quadrature point and weights for Quadrilateral elements per element
ngp = 2 # Number of Guass-Qadrature point in each direction i.e. 4 Guass Point
qp = np.array([-1/np.sqrt(3), 1/np.sqrt(3)]) # Quadrature Points
W = np.array([1,1]) # Weights of QP
nne = 4 # Number of Nodes per elements
ndf = 2 # Number of Degree of freedom per node
## 2.6: System of number of equations for entire geometry
neq = nnd*ndf

#%% Section-3: Boundary conditions i.e prescribing Force and Displacements, but here we are just have both BCs as displacement
##-------------- Prescribing Natural BC via displacement -----------------------------
nnx = nx+1
# Defing the nodes at which force is being applied
nodes_nbc = np.arange(nnd-nnx,nnd)
nbc_df = prescribe_nodal_bc(nodes_nbc,ndf) #nbc_df = nodes for natural BC's degree of freedom (x,y) i.e. 2 = 5*2
nbc_y_df = 2*nodes_nbc +1 # only y perscribed, x-stay free for contrcation (Poisson affect)

##-------------- Prescribing Essential BC via displacement -----------------------------
# Defining nodes at which displacemnt is prescribed
nodes_ebc = np.arange(nnx) 
ebc_df = prescribe_nodal_bc(nodes_ebc,ndf) # ebc_df = nodes for essential BC's degree of freedom (x,y) i.e.2 = 5*2

## The degree of freedom from the nodes which are free from both the BCs
prescribed_df =  np.concatenate([ebc_df, nbc_y_df])
free_df = np.array([d for d in range(neq) if d not in set(prescribed_df)])

## The parent coords of local nodes i.e. corner nodes as per isoparametric mapping, with the same order as the node numbering of element
cord_parent = [(-1,-1),(1,-1),(1,1),(-1,1)]

#%% Section-4: Assemble linear elastic stiffness (K); solving for ke and fe for each element
## CHANGED role: in the nonlinear code this elastic K is used ONLY as the tangent of the very first predictor.
## From the second increment on, the tangent is re-assembled by assemble_global() from the Gauss-point states.
## 4.1: Body force
b_body = np.zeros([nne*ndf, nel]) # element wise, body force matrix, most of the time zero
## 4.2: Systems of equations for entire geometry
# Initialization for K, d and r
K = np.zeros([neq, neq]) # Node wise stiffness matrix
F0 = np.zeros([neq]) # Node wise force vector
## 4.3: Solving for Kd = F element wise
for el in range(nel):
    cord_e = elem_cord[el] # elemental coordinates, element wise
    bf_e = b_body[:,el] # body force elemnet wise
    Ke, fe = elemental_stiffness(nne, ndf,ngp, cord_e, bf_e, qp,W,D)
    elm_node = elements.loc[el,:]
    index = gather_index(nne, ndf, elm_node)
    K, F0 = assembly(K,F0, Ke,fe, index)

#%% Section-4b: Quantities that do not change during the analysis (small-strain theory)
elements_np = elements.to_numpy()
geom = precompute_geometry(elements_np, elem_cord, qp, W, nne, ndf, neq, plate_thickness)  # B-matrix, detJ*w at every Gauss point
E_ext = gauss_extrapolation_matrix(qp)     # Gauss points -> element corners (used for nodal stress/strain)

#%% Section-5: Monitored element details
## 5.1
monitor_node = int(nnd - nnx + nx/2)         # top-center node
monitor_df_y = 2*monitor_node + 1
## 5.2 Finding elements that are touching the "monitor node"
elems_touching_node = []
for el in range(nel):
    node_ids = list(elements.loc[el, :4])
    if monitor_node in node_ids:
        local_i = node_ids.index(monitor_node)
        elems_touching_node.append((el, local_i))
        
#%% Section-6: Displacement controlled deformation steps  (CHANGED: incremental-iterative Newton-Raphson)
Uy_applied = config[6]     # Displacement applied on top nodes of the body as natural BCs,
nsteps = config[7] # Number steps

## 6.1: Initial state- undeformed, virgin material
U = np.zeros(neq)                                    # converged displacement
state = np.zeros((nel, ngp*ngp, n_state))            # converged history at every Gauss point
K_T = K.copy()                                       # tangent of the converged state (elastic at the start)
sigma_gp = np.zeros((nel, ngp*ngp, 3))               # converged Gauss-point stress
strain_gp = np.zeros((nel, ngp*ngp, 3))              # converged Gauss-point strain

## 6.2: Records
Uy_hist, disp_hist, force_hist = [], [], []
global_stress_record, global_strain_record = [], []
U_hist = [] # To store full U at each step
node_syy_hist, node_eyy_hist, node_epbar_hist = [], [], []
plastic_frac_hist, niter_hist = [], []

## 6.3: Increment loop. Displacement increments are halved automatically if Newton-Raphson fails (and grow back after)
dUy_nominal = Uy_applied/nsteps
dUy = dUy_nominal
Uy_conv = 0.0                                        # prescribed top displacement at the last converged state
n_cut = 0
step = 0
while Uy_conv < Uy_applied*(1 - 1e-12):
    dUy_try = min(dUy, Uy_applied - Uy_conv)
    Uy_target = Uy_conv + dUy_try
    ## New values of ALL prescribed DOFs (same order as prescribed_df): bottom clamp = 0, top y-DOFs = Uy_target
    target_p = np.concatenate([np.zeros(len(ebc_df)), np.full(len(nbc_y_df), Uy_target)])
    try:
        res = displacement_increment(U, state, K_T, target_p, prescribed_df, free_df, geom, mat,
                              tol=tol_NR, max_iter=max_iter_NR)
    except NoConvergence as err:
        dUy = dUy_try/2
        n_cut += 1
        print(f"   cut-back: increment {dUy_try:.3e} m failed ({err}); retrying with {dUy:.3e} m")
        if dUy < dUy_nominal/2**max_cutbacks:
            raise RuntimeError("increment became too small; check material parameters / mesh")
        continue
    ## ---- converged: COMMIT the results (history is updated only here) ----
    step += 1
    U, state, K_T = res["U"], res["state"], res["K_T"]
    sigma_gp, strain_gp = res["sigma_gp"], res["strain_gp"]
    Uy_conv = Uy_target
    dUy = min(2*dUy_try, dUy_nominal)
    ## Full internal force F_int (replaces F = K U of the linear code)
    F = res["F_int"]
    ## Reaction force: sum of the y internal forces at the clamped bottom nodes
    R = -F[ebc_df][1::2].sum()
    ## Saving the records
    Uy_hist.append(Uy_conv)
    disp_hist.append(U[monitor_df_y])
    force_hist.append(R)
    global_stress_record.append(R/cross_section_area)         
    global_strain_record.append(U[monitor_df_y]/plate_height) 
    U_hist.append(U.copy())
    plastic_frac_hist.append(res["plastic"].mean())           
    niter_hist.append(res["n_iter"])
    ##++++++++++++++++ Finding stress-strain at monitor node per displacement increment++++++++++++++
    syy_sum, eyy_sum, ep_sum = 0, 0, 0
    for el, local_i in elems_touching_node:
        syy_sum += (E_ext @ sigma_gp[el])[local_i, 1]          
        eyy_sum += (E_ext @ strain_gp[el])[local_i, 1]
        ep_sum  += (E_ext @ state[el, :, 3])[local_i]          # accumulated plastic strain
    ## Reducing the weight to that node shared adjacent elements
    n_touch = len(elems_touching_node)
    node_syy_hist.append(syy_sum / n_touch)
    node_eyy_hist.append(eyy_sum / n_touch)
    node_epbar_hist.append(ep_sum / n_touch)
    print(f"step {step:3d}  Uy = {Uy_conv:.5f} m  NR iterations = {res['n_iter']:2d}  "
          f"force = {R:.4e} N  yielding Gauss points = {100*plastic_frac_hist[-1]:5.1f} %")
U_final = U_hist[-1]
## First increment is still elastic -> its secant slope is the elastic stiffness of the plate
print(f"Initial (elastic) stiffness from first increment: "
      f"{global_stress_record[0]/global_strain_record[0]/1e9:.2f} GPa  (input E = {E/1e9:.1f} GPa)")
first_yield = next((i for i, fr in enumerate(plastic_frac_hist) if fr > 0), None)
if first_yield is not None:
    print(f"First Gauss point yields in increment {first_yield+1} "
          f"(Uy = {Uy_hist[first_yield]:.5f} m, mean strain = {global_strain_record[first_yield]:.5f})")
print(f"Increments: {step}, cut-backs: {n_cut}, total Newton iterations: {sum(niter_hist)}")
#%% Section-7: Plotting
## 7.1 Plotting deformed and undeformed mesh
Ux, Uy = U_final[0::2], U_final[1::2] # extracting x, and y components of U seprately
U_cord = np.array([Ux,Uy]).T
scale = config[8] # the amount of deofrmation is quite low, so to visualize the deformed mesh, we scale up the displacements
fig = plt.figure(figsize=(5,5))
ax = fig.add_subplot()
for ii in range(nel):
    elm = elements.loc[ii]
    node_ids = [elm[0], elm[1], elm[2], elm[3]]
    elm_cord = np.vstack([nodecords.loc[nid] for nid in node_ids] + [nodecords.loc[node_ids[0]]])
    dis_cord = np.vstack([U_cord[nid] for nid in node_ids] + [U_cord[node_ids[0]]])
    #-------------- plots with lables
    undeformed_label = "Undeformed Mesh" if ii == 0 else "_nolegend_"
    deformed_label = "Deformed Mesh" if ii == 0 else "_nolegend_"
    #--------------
    ax.plot(elm_cord[:,0],elm_cord[:,1], color = "k", linestyle = "-", linewidth = 0.5, label= undeformed_label)
    ## add 
    def_cord = elm_cord+(dis_cord*scale)
    ax.plot(def_cord[:,0],def_cord[:,1], color = "r", linestyle = "--", linewidth = 0.5, label=deformed_label)
# ax.set_xlim(-0.25,1.25)
# ax.set_ylim(-0.1,2.5)
ax.legend(loc = "upper right", frameon = False)
ax.set_aspect("equal", adjustable="box")  
plt.savefig("Deformed_vs_undeformed_mesh.png")   
plt.close()

## 7.2: Plotting load vs displacement plot
fig = plt.figure(figsize=(5,5))
ax = fig.add_subplot()
ax.set_box_aspect(1)
ax.plot(disp_hist, force_hist, marker = "H", linestyle= "-", color = "tab:blue")
ax.set_xlabel(r"Displacement ($m$)")
ax.set_ylabel(r"Force ($N$)")
plt.savefig("load_vs_displacement.png")
plt.close()

## 7.3: Stress-Strain plot for the selected node
fig = plt.figure(figsize=(5,5))
ax = fig.add_subplot()
ax.set_box_aspect(1)
ax.plot(node_eyy_hist, np.array(node_syy_hist)/1e6, marker = "H", linestyle= "-", color = "b")
ax.axhline(sigma_y0/1e6, color="gray", linestyle="--", linewidth=0.8)   # initial yield stress
ax.set_xlabel(r"$\varepsilon$")
ax.set_ylabel(r"$\sigma$ ($MPa$)")
plt.savefig("Stress_vs_Strain_plot_at_node.png")
plt.close()

## 7.4: Global engineering stress-strain curve of the plate (reaction force / initial area)
fig = plt.figure(figsize=(5,5))
ax = fig.add_subplot()
ax.set_box_aspect(1)
ax.plot(global_strain_record, np.array(global_stress_record)/1e6, marker = "H", linestyle= "-", color = "tab:green")
ax.axhline(sigma_y0/1e6, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel(r"Engineering strain")
ax.set_ylabel(r"Engineering stress ($MPa$)")
plt.savefig("Global_stress_vs_strain.png")
plt.close()

## 7.5: Contours of von Mises stress and accumulated plastic strain on the final deformed mesh
node_sigma = nodal_average_from_gauss(sigma_gp, elements_np, E_ext, nnd)          # (nnd,3)
node_epbar = nodal_average_from_gauss(state[:, :, 3:4], elements_np, E_ext, nnd)[:, 0]
node_vm = von_mises_stress(node_sigma)
xy_def = nodecords.to_numpy() + scale*U_cord
triangles = []                                    
for el in range(nel):
    n0, n1, n2, n3 = elements_np[el]
    triangles += [[n0, n1, n2], [n0, n2, n3]]
triang = mtri.Triangulation(xy_def[:, 0], xy_def[:, 1], np.array(triangles))
for field, label, fname in [(node_vm/1e6, r"von Mises stress ($MPa$)", "Contour_von_Mises.png"),
                            (node_epbar, r"Accumulated plastic strain $\bar{\varepsilon}^p$", "Contour_plastic_strain.png")]:
    fig = plt.figure(figsize=(4,6))
    ax = fig.add_subplot()
    tpc = ax.tripcolor(triang, field, shading="gouraud", cmap="viridis")
    fig.colorbar(tpc, ax=ax, label=label)
    ax.set_aspect("equal", adjustable="box")
    plt.savefig(fname, bbox_inches="tight")      
    plt.close()
