import argparse
import amigo as am
from amigo.fem.elements import MITCPlate
from amigo.fem import Mesh, Problem, CellType, build_grid, Formulation
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import time


def generate_mesh():
    import gmsh

    gmsh.initialize()
    gmsh.model.add("plate")
    lc = 0.01
    L = 1.0  # length of a segment

    # Geometry points rectangle
    gmsh.model.geo.addPoint(0, 0, 0, lc, 1)
    gmsh.model.geo.addPoint(L, 0, 0, lc, 2)
    gmsh.model.geo.addPoint(L, L, 0, lc, 3)
    gmsh.model.geo.addPoint(0, L, 0, lc, 4)

    gmsh.model.geo.addLine(1, 2, 1)
    gmsh.model.geo.addLine(2, 3, 2)
    gmsh.model.geo.addLine(3, 4, 3)
    gmsh.model.geo.addLine(4, 1, 4)

    gmsh.model.geo.addCurveLoop([1, 2, 3, 4], 1)
    gmsh.model.geo.addPlaneSurface([1], 1)
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(2)
    gmsh.write("plate.inp")

    gmsh.finalize()


def traction(test, soln, data=None, geo=None):
    w = test["w"].value
    fz = 1e3
    return -fz * w


parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
parser.add_argument(
    "--solver",
    dest="solver",
    choices=["cholesky", "cholesky_left", "ldl", "scipy", "cuda"],
    default="cholesky",
)
parser.add_argument(
    "--generate_mesh",
    dest="generate_mesh",
    action="store_true",
    default=False,
    help="Generate mesh",
)
args = parser.parse_args()

if args.generate_mesh:
    generate_mesh()

# Load the plate
mesh = Mesh("plate.inp")

ctype = CellType.QUADRILATERAL
mitc_plate = MITCPlate()
soln_space, geo_space, data_space, output_space = mitc_plate.get_default_spaces()

# Initialize the plate problem
module_name = "plate"
form = Formulation.WEAK
problem = Problem(
    module_name, mesh, soln_space, geo_space, data_space, formulation=form
)

# Add the strain energy contribution
surfaces = ["SURFACE1"]
elem_objs = {
    ctype: mitc_plate.create_element(name="Plate", ctype=ctype, formulation=form)
}
problem.add_integrand("plate", surfaces, elem_objs=elem_objs)

# Add the traction
elem_objs = {
    ctype: mitc_plate.create_element(
        name="Traction", ctype=ctype, integrand=traction, formulation=form
    )
}
problem.add_integrand("traction", surfaces, elem_objs=elem_objs)

# Apply the boundary conditions
names = ["w", "rx", "ry"]
lines = ["LINE1", "LINE2", "LINE3", "LINE4"]
problem.add_boundary_condition("dirichlet", names, lines)

# Create the finite element problem
model = problem.create_model()

if args.build:
    model.build_module()

model.initialize()

print("Number of variables... ", model.num_variables)
print("Number of constraints... ", model.num_constraints)

# Create the vectors and matrices for the model
x = model.create_vector()
g = model.create_vector()
mat = model.create_matrix()

# Copy the data over to the GPU
data = model.get_data_vector()
data.copy_host_to_device()

print("Evaluating the Hessian...")
model.eval_gradient(x, g)
model.eval_hessian(x, mat)

# Solve the equations
print("Solving...")

if args.solver == "cuda":
    from amigo.amigo import CSRMatFactorCuda

    # Duplicate the matrix
    mat_copy = mat.duplicate()
    mat_copy.copy(mat)

    pivot_eps = 1e-12
    solver = CSRMatFactorCuda(mat_copy, pivot_eps)
    solver.factor()

    start_time = time.perf_counter()
    for i in range(10):
        mat_copy.copy(mat)
        solver.factor()
    end_time = time.perf_counter()
    tfactor = (end_time - start_time) / 10

    solver.solve(g.get_vector(), x.get_vector())

    x.copy_device_to_host()
else:
    g.copy_device_to_host()
    mat.copy_data_device_to_host()

    if args.solver == "cholesky" or args.solver == "ldl":
        stype = am.SolverType.CHOLESKY
        if args.solver == "ldl":
            stype = am.SolverType.LDL

        ldl = am.SparseLDL(mat, stype, ustab=1e-4)

        start_time = time.perf_counter()
        flag = ldl.factor()

        # for i in range(10):
        #     flag = ldl.factor()
        end_time = time.perf_counter()
        if flag != 0:
            print(f"LDL factor flag {flag}")

        x[:] = g[:]
        ldl.solve(x.get_vector())
        if stype == am.SolverType.LDL:
            print("Inertia: ", ldl.get_inertia())

        tfactor = (end_time - start_time) / 10
    elif args.solver == "cholesky_left":
        chol = am.SparseCholesky(mat)
        start_time = time.perf_counter()
        for i in range(10):
            flag = chol.factor()
        end_time = time.perf_counter()
        if flag != 0:
            print(f"Cholesky factor flag {flag}")

        x[:] = g[:]
        chol.solve(x.get_vector())

        tfactor = (end_time - start_time) / 10
    elif args.solver == "scipy":
        csr = am.tocsr(mat)

        # This isn't a completely fair comparison
        start_time = time.perf_counter()
        x[:] = spsolve(csr, g[:])
        end_time = time.perf_counter()

        tfactor = end_time - start_time

print(f"Factor time... {tfactor:.6f} seconds")

print("Plotting...")
grid = build_grid(problem, "w", x)
grid.plot(scalars="w", cmap="coolwarm", show_edges=True)
