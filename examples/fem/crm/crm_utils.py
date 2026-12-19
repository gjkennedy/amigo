import amigo as am
from amigo.fem import (
    Mesh,
    Problem,
    CellType,
    SolutionSpace,
    FunctionSpace,
    Space,
    Conformity,
    Formulation,
)
from amigo.fem.elements import MITCShell
from amigo.fem.visualization import build_cell_grid


def traction(soln, geo=None, data=None):
    w = soln["w"].value
    fz = 10e3  # 1 kN / m^2

    return -w * fz


def traction_weak(test, soln, geo=None, data=None):
    w_t = test["w"].value
    fz = 10e3  # 1 kN / m^2

    return -w_t * fz


class IsoConstitutive:
    def __init__(
        self,
        thickness_scale=0.01,
        E=70e9,
        nu=0.3,
        ks=0.8333,
        penalty=1e-4,
        rho=2700.0,
        allow=120e6,
        form="reduced",
    ):

        self.thickness_scale = thickness_scale
        self.E = E
        self.nu = nu
        self.ks = ks
        self.penalty = penalty
        self.rho = rho
        self.allow = allow
        self.form = form

    def constitutive(self, soln, data=None, geo=None):
        # Evaluate the constitutive properties based on the thickness
        if self.form == "full":
            t = self.thickness_scale * soln["t"].value
        else:
            t = self.thickness_scale * data["t"].value

        G = 0.5 * self.E / (1.0 + self.nu)
        D = self.E / (1.0 - self.nu**2)

        A11 = D * t
        A12 = self.nu * A11
        A22 = A11
        A66 = 0.5 * A11 * (1 - self.nu)

        D11 = D * t**3 / 12.0
        D12 = self.nu * D11
        D22 = D11
        D66 = 0.5 * D11 * (1 - self.nu)

        As44 = self.ks * G * t
        As55 = As44

        # Drill penalty
        kdrill = t * self.E * self.penalty

        return (A11, A12, A22, A66), (D11, D12, D22, D66), (As44, As55), kdrill

    def compute_vm(self, h, ex0, ey0, gxy0, kx, ky, kxy):
        D = self.E / (1.0 - self.nu**2)

        exx = ex0 + h * kx
        eyy = ey0 + h * ky
        gxy = gxy0 + h * kxy

        sxx = D * (exx + self.nu * eyy)
        syy = D * (eyy + self.nu * exx)
        sxy = 0.5 * (1.0 - self.nu) * D * gxy

        eps = 1e-4
        vm = am.sqrt(eps + 0.5 * ((sxx - syy) ** 2 + sxx**2 + syy**2) + 3 * sxy**2)

        return vm

    def von_mises(self, soln, data=None, geo=None):
        if self.form == "full":
            t = self.thickness_scale * soln["t"].value
        else:
            t = self.thickness_scale * data["t"].value

        # Planar strains
        ex0 = soln["ex"].value
        ey0 = soln["ey"].value
        gxy0 = soln["gxy"].value

        # Gradients for the bending terms
        u1x, u1y = soln["u1"].grad
        v1x, v1y = soln["v1"].grad
        kx = u1x
        ky = v1y
        kxy = u1y + v1x

        vm_t = self.compute_vm(0.5 * t, ex0, ey0, gxy0, kx, ky, kxy)
        vm_b = self.compute_vm(-0.5 * t, ex0, ey0, gxy0, kx, ky, kxy)

        stress = am.max2(vm_t, vm_b) / self.allow

        return {"stress": stress}

    def pointwise_mass(self, soln, data=None, geo=None):
        if self.form == "full":
            t = self.thickness_scale * soln["t"].value
        else:
            t = self.thickness_scale * data["t"].value

        return {"mass": self.rho * t}


def build_crm_model(filename="CRM_box_2nd.bdf", build=False):
    # Load the mesh
    mesh = Mesh(filename)
    domains = mesh.get_domain_names()

    constitutive_obj = IsoConstitutive()

    # Create the shell element
    ctype = CellType.QUADRILATERAL
    mitc_shell = MITCShell(constitutive=constitutive_obj.constitutive)
    soln_space, geo_space, data_space, output_space = mitc_shell.get_default_spaces()

    # Set up the data space so that it's constant over each component
    const = FunctionSpace(func_space=Space.CONST, conformity=Conformity.COMPONENT)
    data_space = SolutionSpace({"data": {"t": const}})

    # Compute the output
    module_name = "crm_module"
    problem = Problem(module_name, mesh, soln_space, geo_space, data_space)

    # Add the shell element
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Shell", ctype=ctype, soln_space=soln_space, data_space=data_space
        )
    }
    problem.add_integrand("shell", domains, elem_objs=elem_objs)

    # Add the shell traction
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Traction",
            ctype=ctype,
            soln_space=soln_space,
            data_space=data_space,
            integrand=traction,
        )
    }
    problem.add_integrand("traction", domains, elem_objs=elem_objs)

    # # Add a field output
    # L2 = FunctionSpace(func_space=Space.L2, degree=0)
    # output_space = SolutionSpace({"output": {"stress": L2}}, domains=domains)
    # output_objs = {
    #     ctype: mitc_shell.create_element_field_output(
    #         "stress",
    #         ctype,
    #         soln_space=soln_space,
    #         data_space=data_space,
    #         output_space=output_space,
    #         output_function=constitutive_obj.von_mises,
    #     )
    # }

    # problem.add_field_output(
    #     "stress", output_space, domains=domains, output_objs=output_objs
    # )

    # # Add an integrated output
    # output_objs = {
    #     ctype: mitc_shell.create_element_output(
    #         name="Mass",
    #         ctype=ctype,
    #         output_names=["mass"],
    #         output_function=constitutive_obj.pointwise_mass,
    #         data_space=data_space,
    #     )
    # }

    # names = ["mass"]
    # problem.add_integrated_output(
    #     "mass", domains=domains, output_names=names, output_objs=output_objs
    # )

    # Add the shell normals
    MITCShell.add_shell_normals(problem, domains)

    # Create the model
    model = problem.create_model()

    # Add the shell normals to the output
    if build:
        model.build_module()

    model.initialize()

    # Set the shell normals
    MITCShell.set_shell_normals(model)

    design_var_names = []
    for domain in domains:
        design_var_names.append(f"data.t.{domain}")

    return problem, model, domains, design_var_names


def build_crm_full_space_model(filename="CRM_box_2nd.bdf", build=False):
    # Load the mesh
    mesh = Mesh(filename)
    domains = mesh.get_domain_names()

    constitutive_obj = IsoConstitutive()

    # Create the shell element
    ctype = CellType.QUADRILATERAL
    mitc_shell = MITCShell(constitutive=constitutive_obj.constitutive)
    _, geo_space, data_space, output_space = mitc_shell.get_default_spaces()

    # Set the custom solution space object
    H1 = FunctionSpace(func_space=Space.H1, degree=1, conformity=Conformity.GLOBAL)
    const = FunctionSpace(func_space=Space.CONST, conformity=Conformity.COMPONENT)
    data_space = SolutionSpace({"data": {"t": const}})
    soln_space = SolutionSpace({"soln": {("u", "v", "w", "rx", "ry", "rz"): H1}})
    # soln_space = SolutionSpace(
    #     {"soln": {("u", "v", "w", "rx", "ry", "rz"): H1}, "thickness": {"t": const}},
    # )

    # Compute the output
    module_name = "crm_full_space_module"
    problem = Problem(
        module_name,
        mesh,
        soln_space,
        geo_space,
        data_space,
        formulation=Formulation.WEAK,
    )

    # Add the shell element
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Shell",
            ctype=ctype,
            soln_space=soln_space,
            data_space=data_space,
            formulation=Formulation.WEAK,
        )
    }
    problem.add_integrand("shell", domains, elem_objs=elem_objs)

    # Add the shell traction
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Traction",
            ctype=ctype,
            soln_space=soln_space,
            data_space=data_space,
            integrand=traction_weak,
            formulation=Formulation.WEAK,
        )
    }
    problem.add_integrand("traction", domains, elem_objs=elem_objs)

    # # Add a field output
    # L2 = FunctionSpace(func_space=Space.L2, degree=0)
    # output_space = SolutionSpace({"output": {"stress": L2}}, domains=domains)
    # output_objs = {
    #     ctype: mitc_shell.create_element_field_output(
    #         "stress",
    #         ctype,
    #         soln_space=soln_space,
    #         data_space=data_space,
    #         output_space=output_space,
    #         output_function=constitutive_obj.von_mises,
    #     )
    # }

    # problem.add_field_output(
    #     "stress", output_space, domains=domains, output_objs=output_objs
    # )

    # # Add an integrated output
    # output_objs = {
    #     ctype: mitc_shell.create_element_output(
    #         name="Mass",
    #         ctype=ctype,
    #         output_names=["mass"],
    #         output_function=constitutive_obj.pointwise_mass,
    #         data_space=data_space,
    #     )
    # }

    # names = ["mass"]
    # problem.add_integrated_output(
    #     "mass", domains=domains, output_names=names, output_objs=output_objs
    # )

    # Add the shell normals
    MITCShell.add_shell_normals(problem, domains)

    # Create the model
    model = problem.create_model()

    # Add the shell normals to the output
    if build:
        model.build_module()

    model.initialize()

    # Set the shell normals
    MITCShell.set_shell_normals(model)

    design_var_names = []
    for domain in domains:
        design_var_names.append(f"data.t.{domain}")

    return problem, model, domains, design_var_names


def write_cell_output(problem, name, output, domains, filename):
    grid = build_cell_grid(problem, name, output, domains=domains)
    grid.save(filename)
