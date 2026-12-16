import amigo as am
import numpy as np  # used for plotting/analysis
import argparse
from amigo.fem import (
    Mesh,
    Problem,
    SolutionSpace,
    build_grid,
)


def potential_plane_stress(soln, data=None, geo=None):
    """Strain energy density"""
    # Displacement gradients in physical space
    ux, uy = soln["u"].grad
    vx, vy = soln["v"].grad

    # Strain components
    exx = ux
    eyy = vy
    exy = vx + uy

    # Set up the material penalization
    p = 3
    rho = soln["rho"].value
    rho0 = data["rho0"].value

    # Material properties (hardcoded or pull from data)
    E0 = 1e-3
    E1 = 1.0
    nu = 0.3

    # Compute the penalty
    const = rho0**p
    factor = p * rho0 ** (p - 1)
    E = E0 + (E1 - E0) * (const + factor * (rho - rho0))
    c = E / (1.0 - nu**2)  # poisson's ratio

    # Constitutive matrix C acting on [e11, e22, e12]
    # W = 0.5 * eT C e
    W = 0.5 * c * (exx**2 + eyy**2 + 2.0 * nu * exx * eyy + 0.5 * (1.0 - nu) * exy**2)

    return W


def potential_helmholz_filter(soln, data=None, geo=None):
    """Potential filter"""
    rho = soln["rho"].value
    rhox, rhoy = soln["rho"].grad

    r = 0.1

    return 0.5 * (rho * rho + r**2 * (rhox**2 + rhoy**2)) - 1.0


def potential_traction(soln, data=None, geo=None):
    """External Work Line integral integrand"""
    u = soln["u"].value
    v = soln["v"].value

    # traction force for element
    # W = uT t
    tx = 0
    ty = -1

    W = u * tx + v * ty
    return -W


parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
args = parser.parse_args()

# Two displacement DOFs per node
soln_space = SolutionSpace({"soln": {("u", "v", "rho"): "H1"}})
geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
data_space = SolutionSpace({"data": {"rho0": "H1"}})

mesh = Mesh("plate.inp")

module_name = "compliance_module"
problem = Problem(module_name, mesh, soln_space, geo_space, data_space)

domains = ["SURFACE1"]
problem.add_integrand("plane_stress", domains, potential_plane_stress)
problem.add_integrand("helmholtz", domains, potential_helmholz_filter)
problem.add_integrand("traction", "LINE2", potential_traction)

# Add the boundary conditions
problem.add_boundary_condition("dirichlet", ["u", "v"], "LINE4")

model = problem.create_model()

if args.build:
    model.build_module()

# Set the lower/upper values

model.initialize()

data = model.get_data_vector()
data["data.rho0"] = 1.0

# Create the vectors and matrices for the model
x = model.create_vector()

x["soln.rho"] = 1.0

g = model.create_vector()
mat = model.create_matrix()

print("Evaluating the Hessian...")
model.eval_gradient(x, g)
model.eval_hessian(x, mat)

# Solve the equations
print("Solving...")
chol = am.SparseLDL(mat, solver_type=am.SolverType.CHOLESKY)
flag = chol.factor()

# Solve the equations
x[:] = -g[:]
chol.solve(x.get_vector())

u = x["soln.u"]
v = x["soln.v"]

# Plot the solution
grid = build_grid(problem, "u", x)
grid.plot(scalars="u", cmap="coolwarm", show_edges=True)
