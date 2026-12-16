import argparse
import numpy as np
import amigo as am
from utils import compute_coefficients, get_exact_solution
import time
from amigo.fem import (
    Mesh,
    Problem,
    CellType,
    SolutionSpace,
    Formulation,
    FunctionSpace,
    Space,
)
from amigo.fem.elements import MITCShell
from amigo.fem.visualization import build_grid, build_cell_grid
from scipy.sparse.linalg import spsolve
from amigo.fem.quadrature import QuadQuadrature


def generate_mesh(
    num_elems_circ=512, num_elems_axial=256, R=1.0, L=2.0, structured=True, degree=1
):
    import gmsh

    gmsh.initialize()
    gmsh.model.add("cylinder")

    # Use the built-in geo kernel
    geo = gmsh.model.geo

    # Estimate the characteristic element size
    h_circ = 2.0 * np.pi * R / num_elems_circ
    h_axial = L / num_elems_axial
    h = np.sqrt(h_circ * h_axial)

    # Create a rectangular parametric domain:
    # s in [0, 2*pi*R], z in [0, H]
    p1 = geo.addPoint(0.0, 0.0, 0.0)
    p2 = geo.addPoint(2.0 * np.pi * R, 0.0, 0.0)
    p3 = geo.addPoint(2.0 * np.pi * R, L, 0.0)
    p4 = geo.addPoint(0.0, L, 0.0)

    l1 = geo.addLine(p1, p2)
    l2 = geo.addLine(p2, p3)
    l3 = geo.addLine(p3, p4)
    l4 = geo.addLine(p4, p1)

    loop = geo.addCurveLoop([l1, l2, l3, l4])
    surf = geo.addPlaneSurface([loop])

    # Structured mesh constraints
    # Number of points = number of elements + 1
    geo.mesh.setTransfiniteCurve(l1, num_elems_circ + 1)
    geo.mesh.setTransfiniteCurve(l3, num_elems_circ + 1)
    geo.mesh.setTransfiniteCurve(l2, num_elems_axial + 1)
    geo.mesh.setTransfiniteCurve(l4, num_elems_axial + 1)

    # Create a structured mesh
    if structured:
        geo.mesh.setTransfiniteSurface(surf)
        geo.mesh.setRecombine(2, surf)

    geo.synchronize()

    if not structured:
        # Unstructured quadrilateral mesh
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)

    if degree >= 2:
        gmsh.option.setNumber("Mesh.ElementOrder", 2)

    # Generate the flat quad mesh
    gmsh.model.mesh.generate(2)

    # Verify that all surface elements are four-node quads
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(2)

    for elem_type, tags in zip(elem_types, elem_tags):
        if elem_type not in (3, 10, 16) and len(tags) > 0:
            gmsh.finalize()
            raise RuntimeError("Mesh contains non-quad elements")

    node_tags, coords, _ = gmsh.model.mesh.getNodes()

    for i, tag in enumerate(node_tags):
        s = coords[3 * i + 0]
        z = coords[3 * i + 1]

        theta = s / R
        x = R * np.cos(theta)
        y = R * np.sin(theta)

        gmsh.model.mesh.setNode(int(tag), [x, y, z], [])

    # Remove duplicate nodes on the seam
    gmsh.model.mesh.removeDuplicateNodes()

    # Save
    gmsh.write("cylinder.inp")
    gmsh.finalize()


def traction(soln, geo=None, data=None):
    u = soln["u"].value
    v = soln["v"].value
    w = soln["w"].value

    x = geo["x"].value
    y = geo["y"].value
    z = geo["z"].value

    # nx = geo["nx"].value
    # ny = geo["ny"].value
    # nz = geo["nz"].value

    R = 1.0
    nx = geo["x"].value / R
    ny = geo["y"].value / R
    nz = 0.0

    R = 1.0
    L = 2.0
    M = 4.0
    N = 3.0

    alpha = M / R
    beta = N * np.pi / L

    theta = am.atan2(x, y)

    # Make the pressure dependent on the coordinate
    pressure = am.sin(alpha * R * theta) * am.sin(beta * z)

    # Set the work term
    W = pressure * (u * nx + v * ny + w * nz)

    return -W


def local_error(soln, geo=None, data=None):
    U = data["U"].value
    V = data["V"].value
    W = data["W"].value
    x = geo["x"].value
    y = geo["y"].value
    z = geo["z"].value

    R = 1.0
    L = 2.0
    M = 4.0
    N = 3.0

    theta = am.atan2(x, y)
    s = R * theta

    alpha = M / R
    beta = N * np.pi / L

    # This is in the coordinate system aligned with x = axial direction
    # v = tangential, w = circumferential directions
    axial = U * am.sin(alpha * s) * am.cos(beta * z)
    tangent = V * am.cos(alpha * s) * am.sin(beta * z)
    circum = W * am.sin(alpha * s) * am.sin(beta * z)

    # Use these values to find the local coordinates
    u = circum * (x / R) + tangent * (y / R)
    v = circum * (y / R) - tangent * (x / R)
    w = axial

    u0 = soln["u"].value
    v0 = soln["v"].value
    w0 = soln["w"].value

    return {"error": (u - u0) ** 2 + (v - v0) ** 2 + (w - w0) ** 2}


# def local_value(soln, geo=None, data=None):
#     # Gradients for the bending terms
#     # u1x, u1y = soln["u1"].grad
#     # v1x, v1y = soln["v1"].grad

#     # # In-plane strains from MITC interpolation
#     ex = soln["ex"].value
#     ey = soln["ey"].value
#     # gxy = soln["gxy"].value

#     # # Shear strains from MITC interpolation
#     # gxz = soln["gxz"].value
#     # gyz = soln["gyz"].value

#     # kx = u1x
#     # ky = v1y

#     # return {"viz": kx + ky}

#     return {"viz": ex + ey}


parser = argparse.ArgumentParser()
parser.add_argument("--build", action="store_true", default=False)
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
)
parser.add_argument(
    "--unstructured",
    dest="unstructured",
    action="store_true",
    default=False,
)
parser.add_argument(
    "--num_elems_axial",
    type=int,
    default=256,
    help="number of elements in the axial direction",
)
parser.add_argument("--degree", type=int, default=1, help="element degree")
args = parser.parse_args()

if args.generate_mesh:
    num_elems_axial = args.num_elems_axial
    num_elems_circ = 2 * args.num_elems_axial

    structured = not args.unstructured
    generate_mesh(
        num_elems_axial=num_elems_axial,
        num_elems_circ=num_elems_circ,
        structured=structured,
    )


def compute_error(
    mesh_file="cylinder.inp", plot=False, build=False, filename="solution.vtu", degree=1
):
    # Load the mesh
    mesh = Mesh(mesh_file)

    surfaces = ["SURFACE1"]
    bottom_line = "LINE3"
    top_line = "LINE1"

    # Create the shell element
    ctype = CellType.QUADRILATERAL
    mitc_shell = MITCShell()
    soln_space, geo_space, data_space, output_space = mitc_shell.get_default_spaces(
        degree=degree
    )
    data_space = SolutionSpace({"data": {("U", "V", "W"): "const"}})

    module_name = "cylinder_module"
    form = Formulation.POTENTIAL
    problem = Problem(
        module_name, mesh, soln_space, geo_space, data_space, formulation=form
    )

    # Add the shell element
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Shell",
            ctype=ctype,
            soln_space=soln_space,
            data_space=data_space,
            degree=degree,
        )
    }
    problem.add_integrand("shell", surfaces, elem_objs=elem_objs)

    # Add the surface traction
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Traction",
            ctype=ctype,
            soln_space=soln_space,
            data_space=data_space,
            integrand=traction,
            degree=degree,
        ),
    }
    problem.add_integrand("traction", surfaces, elem_objs=elem_objs)

    # Apply the boundary conditions
    names = ["u", "v", "rz"]
    problem.add_boundary_condition("dirichlet", names, bottom_line)
    problem.add_boundary_condition("dirichlet", names, top_line)

    # Add the shell normals to the output
    MITCShell.add_shell_normals(
        problem, domains=surfaces, output_space=output_space, degree=degree
    )

    # Create the quadrature instance
    quadrature = QuadQuadrature(degree + 1)

    output_objs = {
        ctype: mitc_shell.create_element_output(
            name="Error",
            ctype=ctype,
            output_names=["error"],
            output_function=local_error,
            data_space=data_space,
            quadrature=quadrature,
            degree=degree,
        )
    }

    names = ["error"]
    problem.add_integrated_output(
        "error", domains=surfaces, output_names=names, output_objs=output_objs
    )

    # # Add a field output
    # L2 = FunctionSpace(func_space=Space.L2, degree=0)
    # output_space = SolutionSpace({"output": {"viz": L2}}, domains=surfaces)
    # output_objs = {
    #     ctype: mitc_shell.create_element_field_output(
    #         "Viz",
    #         ctype,
    #         soln_space=soln_space,
    #         data_space=data_space,
    #         output_space=output_space,
    #         output_function=local_value,
    #     )
    # }

    # problem.add_field_output(
    #     "viz", output_space, domains=surfaces, output_objs=output_objs
    # )

    # Create the model
    model = problem.create_model()

    # Add a fixed boundary condition for the zeroth node.
    model.add_fixed("soln.w[0]")

    if build:
        model.build_module()

    model.initialize()

    # Set the shell normals
    MITCShell.set_shell_normals(model)

    print("Number of variables... ", model.num_variables)
    num_nodes = model.num_variables / 6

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

    num_factors = 1
    if args.solver == "cuda":
        from amigo.amigo import CSRMatFactorCuda

        # Duplicate the matrix
        mat_copy = mat.duplicate()
        mat_copy.copy(mat)

        pivot_eps = 1e-12
        solver = CSRMatFactorCuda(mat_copy, pivot_eps)
        solver.factor()

        start_time = time.perf_counter()
        for i in range(num_factors):
            mat_copy.copy(mat)
            solver.factor()
        end_time = time.perf_counter()
        tfactor = (end_time - start_time) / num_factors

        solver.solve(g.get_vector(), x.get_vector())

        x.copy_device_to_host()
    else:
        g.copy_device_to_host()
        mat.copy_data_device_to_host()

        if args.solver == "cholesky" or args.solver == "ldl":
            stype = am.SolverType.CHOLESKY
            if args.solver == "ldl":
                stype = am.SolverType.LDL

            ldl = am.SparseLDL(mat, stype, ustab=0.05)
            flag = ldl.factor()

            start_time = time.perf_counter()
            for i in range(num_factors):
                flag = ldl.factor()
            end_time = time.perf_counter()
            if flag != 0:
                print(f"LDL factor flag {flag}")

            x[:] = g[:]
            ldl.solve(x.get_vector())
            if stype == am.SolverType.LDL:
                print("Inertia: ", ldl.get_inertia())

            tfactor = (end_time - start_time) / num_factors
        elif args.solver == "cholesky_left":
            chol = am.SparseCholesky(mat)
            start_time = time.perf_counter()
            for i in range(num_factors):
                flag = chol.factor()
            end_time = time.perf_counter()
            if flag != 0:
                print(f"Cholesky factor flag {flag}")

            x[:] = g[:]
            chol.solve(x.get_vector())

            tfactor = (end_time - start_time) / num_factors
        elif args.solver == "scipy":
            csr = am.tocsr(mat)

            # This isn't a completely fair comparison
            start_time = time.perf_counter()
            x[:] = spsolve(csr, g[:])
            end_time = time.perf_counter()

            tfactor = end_time - start_time

    print(f"Factor time... {tfactor:.6f} seconds")

    # u_ex, v_ex, w_ex = get_exact_solution(data["geo.x"], data["geo.y"], data["geo.z"])
    # x["soln.u"] = u_ex
    # x["soln.v"] = v_ex
    # x["soln.w"] = w_ex

    # w = x["soln.w"]
    # w_diff = w - w_ex
    # print("Error = ", np.max(np.absolute(w_diff)) / np.max(w))

    U, V, W, theta, phi = compute_coefficients()
    data = model.get_data_vector()
    data["data.U"] = U
    data["data.V"] = V
    data["data.W"] = W

    outputs = model.create_output_vector()
    model.compute_output(x, outputs)

    # R = 1.0
    # L = 2.0
    # error = np.fabs(outputs["error.error"][0] - 2 * np.pi * R * L)

    error = np.sqrt(outputs["error.error"][0])

    # Plot the mesh
    # if plot:
    # grid = build_grid(problem, "w", x, surfaces)
    # grid.plot(scalars="w", cmap="coolwarm", show_edges=True)

    # grid = build_cell_grid(problem, "viz", outputs["output.viz"], domains=surfaces)
    # grid.save(filename)

    return error, num_nodes


build = args.build

n_range = range(32, 196 + 1, 16)  # range(16, 256 + 1, 8)
if args.degree >= 2:
    n_range = range(32, 96 + 1, 8)


error_values = []
delta = []
for n in n_range:
    num_elems_axial = n
    num_elems_circ = 2 * n
    generate_mesh(
        num_elems_axial=num_elems_axial,
        num_elems_circ=num_elems_circ,
        structured=True,
        degree=args.degree,
    )

    plot = False
    if n == 196:
        plot = True

    error, num_nodes = compute_error(
        build=build, plot=plot, filename="structured_solution.vtu", degree=args.degree
    )
    build = False

    delta.append(1.0 / np.sqrt(num_nodes))
    error_values.append(error)

np.savetxt("convergence_structured.txt", np.column_stack((delta, error_values)))

error_values = []
delta = []
for n in n_range:
    num_elems_axial = n
    num_elems_circ = 2 * n
    generate_mesh(
        num_elems_axial=num_elems_axial,
        num_elems_circ=num_elems_circ,
        structured=False,
        degree=args.degree,
    )

    plot = False
    if n == 196:
        plot = True

    error, num_nodes = compute_error(
        build=build, plot=plot, filename="unstructured_solution.vtu", degree=args.degree
    )
    build = False

    delta.append(1.0 / np.sqrt(num_nodes))
    error_values.append(error)

np.savetxt("convergence_unstructured.txt", np.column_stack((delta, error_values)))

# compute_error(mesh_file="cylinder.inp", plot=True, build=args.build, degree=args.degree)
