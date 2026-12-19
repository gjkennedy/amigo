import numpy as np
import amigo as am
from itertools import product
from ..element import (
    MITCElement,
    MITCElementOutput,
    MITCElementFieldOutput,
    MITCTyingStrain,
    MITCStrainComponent,
)
from ..cell_types import CellType
from ..fem_space import (
    Space,
    FunctionSpace,
    SolutionSpace,
    Conformity,
    Formulation,
)
from ..basis import make_basis, H1Value, QuadLagrangeBasis, dot_product
from ..quadrature import make_quadrature


def matmul(A, B, alpha=1):
    if alpha == 1:
        return [
            [sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))]
            for i in range(len(A))
        ]
    else:
        return [
            [
                alpha * sum(A[i][k] * B[k][j] for k in range(len(B)))
                for j in range(len(B[0]))
            ]
            for i in range(len(A))
        ]


class NaturalShellGeoBasis(QuadLagrangeBasis):
    """Shell Geometry Basis --> Computes Jacobian"""

    def __init__(self, names, space, kind="data"):
        super().__init__(names, space, kind=kind)

    def cross(self, a, b):
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    def dot(self, a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def compute_transform(self, geo):
        x1, x2 = geo["x"].grad
        y1, y2 = geo["y"].grad
        z1, z2 = geo["z"].grad

        nx0 = geo["nx"].value
        ny0 = geo["ny"].value
        nz0 = geo["nz"].value

        nx1, nx2 = geo["nx"].grad
        ny1, ny2 = geo["ny"].grad
        nz1, nz2 = geo["nz"].grad

        # Compute the normalized direction from the interpolation of the
        # nodal normal vectors. This is used to compute the transformation
        n0_norm = am.sqrt(nx0**2 + ny0**2 + nz0**2)
        n0_inv = 1.0 / n0_norm
        nx = n0_inv * nx0
        ny = n0_inv * ny0
        nz = n0_inv * nz0

        # Project x,1 into the tangent plane of n
        x1_dot_n = x1 * nx + y1 * ny + z1 * nz

        t1x0 = x1 - x1_dot_n * nx
        t1y0 = y1 - x1_dot_n * ny
        t1z0 = z1 - x1_dot_n * nz
        t1_inv = 1.0 / am.sqrt(t1x0**2 + t1y0**2 + t1z0**2)

        t1x = t1_inv * t1x0
        t1y = t1_inv * t1y0
        t1z = t1_inv * t1z0

        # Find the second in-plane direction t2 = n x t1
        t2x = ny * t1z - nz * t1y
        t2y = nz * t1x - nx * t1z
        t2z = nx * t1y - ny * t1x

        # Form the transformation matrix
        T = [
            [t1x, t2x, nx],
            [t1y, t2y, ny],
            [t1z, t2z, nz],
        ]

        # Compute the matrix: Jinv = X,xi^{-1} * T
        # [x,1  x,2  n0x]^{-1} [t1x   t2x   nx]   [ *   *   0 ]
        # [y,1  y,2  n0y]      [t1y   t2y   ny] = [ *   *   0 ]
        # [z,1  z,2  n0z]      [t1z   t2z   nz]   [ *   *   * ]
        # Note that since n0 is parallel with n, the resulting matrix is

        # Form the columns of the A matrix:
        a1 = [x1, y1, z1]
        a2 = [x2, y2, z2]
        n0 = [nx0, ny0, nz0]

        # Compute the rows of A^{-1}
        c1 = self.cross(a2, n0)
        c2 = self.cross(n0, a1)
        c3 = self.cross(a1, a2)

        # Complete the inverse for A
        detA = self.dot(a1, c1)
        detA_inv = 1.0 / detA

        Ainv = [[detA_inv * c[i] for i in range(3)] for c in [c1, c2, c3]]

        # Find Jinv = X,xi^{-1} * T
        Jinv = [
            [sum(Ainv[i][k] * T[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]

        # Set the derivative of A with respect to the z coordinate
        Az = [
            [nx1, nx2, 0.0],
            [ny1, ny2, 0.0],
            [nz1, nz2, 0.0],
        ]

        # Compute zJinv = -X,xi^{-1} * n0,xi * X,xi^{-1} * T
        zJinv = matmul(Ainv, matmul(Az, Jinv), alpha=-1)

        # Set the determinant of the Jacobian
        detJ = detA

        # To transform derivatives into the local coordinates
        return {"detJ": detJ, "Jinv": Jinv, "zJinv": zJinv, "T": T}


class ShellSolnBasis(QuadLagrangeBasis):
    def __init__(self, kind: str = "input", degree: int = 1):
        names = ["u", "v", "w", "rx", "ry", "rz"]
        space = FunctionSpace(func_space=Space.H1, degree=degree)
        super().__init__(names, space, kind=kind)

    def eval(self, comp, pt):
        xi = pt[0]
        eta = pt[1]

        # Evaluate the monomials
        N = self.vand.eval_basis(xi, eta)

        # Evaluate the derivatives of the monomials
        Nxi, Neta = self.vand.eval_basis_grad(xi, eta)

        # The number of nodes
        nnodes = len(N)

        # Get the rotations at the nodes
        ry = comp.inputs["ry"]
        rx = comp.inputs["rx"]
        rz = comp.inputs["rz"]

        # Get the normals at the nodes
        nx = comp.data["nx"]
        ny = comp.data["ny"]
        nz = comp.data["nz"]

        # Set up dx, dy, dz to interpolate the directors from the nodes
        dx = [None] * nnodes
        dy = [None] * nnodes
        dz = [None] * nnodes
        for i in range(nnodes):
            dx[i] = ry[i] * nz[i] - rz[i] * ny[i]
            dy[i] = rz[i] * nx[i] - rx[i] * nz[i]
            dz[i] = rx[i] * ny[i] - ry[i] * nx[i]

        soln = {}
        for name in self.names:
            if self.kind == "input":
                u = comp.inputs[name]
            elif self.kind == "data":
                u = comp.data[name]
            elif self.kind == "multiplier":
                u = comp.constraints.get_multipliers()[name]

            soln[name] = H1Value(
                value=dot_product(u, N, n=nnodes),
                grad=[dot_product(u, Nxi, n=nnodes), dot_product(u, Neta, n=nnodes)],
            )

        for name, u in zip(["dx", "dy", "dz"], [dx, dy, dz]):
            soln[name] = H1Value(
                value=dot_product(u, N, n=nnodes),
                grad=[dot_product(u, Nxi, n=nnodes), dot_product(u, Neta, n=nnodes)],
            )

        return soln

    def transform(self, Jdict, orig):
        # Get the transformation information
        Jinv = Jdict["Jinv"]
        zJinv = Jdict["zJinv"]
        T = Jdict["T"]

        # Compute the the values
        soln = {}

        u1, u2 = orig["u"].grad
        v1, v2 = orig["v"].grad
        w1, w2 = orig["w"].grad

        dx = orig["dx"].value
        dy = orig["dy"].value
        dz = orig["dz"].value

        dx1, dx2 = orig["dx"].grad
        dy1, dy2 = orig["dy"].grad
        dz1, dz2 = orig["dz"].grad

        # The interpolated values from the solution field
        soln["u"] = H1Value(value=orig["u"].value)
        soln["v"] = H1Value(value=orig["v"].value)
        soln["w"] = H1Value(value=orig["w"].value)

        soln["rx"] = H1Value(value=orig["rx"].value)
        soln["ry"] = H1Value(value=orig["ry"].value)
        soln["rz"] = H1Value(value=orig["rz"].value)

        # Compute c = T^{T} * [d,1  d,2  0]
        c11 = T[0][0] * dx1 + T[1][0] * dy1 + T[2][0] * dz1
        c21 = T[0][1] * dx1 + T[1][1] * dy1 + T[2][1] * dz1

        c12 = T[0][0] * dx2 + T[1][0] * dy2 + T[2][0] * dz2
        c22 = T[0][1] * dx2 + T[1][1] * dy2 + T[2][1] * dz2

        c31 = T[0][2] * dx1 + T[1][2] * dy1 + T[2][2] * dz1
        c32 = T[0][2] * dx2 + T[1][2] * dy2 + T[2][2] * dz2

        # Compute b = T^{T} * [u,1  u,2  d]
        b11 = T[0][0] * u1 + T[1][0] * v1 + T[2][0] * w1
        b12 = T[0][0] * u2 + T[1][0] * v2 + T[2][0] * w2
        b13 = T[0][0] * dx + T[1][0] * dy + T[2][0] * dz

        b21 = T[0][1] * u1 + T[1][1] * v1 + T[2][1] * w1
        b22 = T[0][1] * u2 + T[1][1] * v2 + T[2][1] * w2
        b23 = T[0][1] * dx + T[1][1] * dy + T[2][1] * dz

        b31 = T[0][2] * u1 + T[1][2] * v1 + T[2][2] * w1
        b32 = T[0][2] * u2 + T[1][2] * v2 + T[2][2] * w2
        b33 = T[0][2] * dx + T[1][2] * dy + T[2][2] * dz

        def row_transform(c1, c2, b1, b2, b3):
            r1 = (
                c1 * Jinv[0][0]
                + c2 * Jinv[1][0]
                + b1 * zJinv[0][0]
                + b2 * zJinv[1][0]
                + b3 * zJinv[2][0]
            )

            r2 = (
                c1 * Jinv[0][1]
                + c2 * Jinv[1][1]
                + b1 * zJinv[0][1]
                + b2 * zJinv[1][1]
                + b3 * zJinv[2][1]
            )

            return [r1, r2]

        # Compute c * Jinv + b * zJinv
        soln["u1"] = H1Value(grad=row_transform(c11, c12, b11, b12, b13))
        soln["v1"] = H1Value(grad=row_transform(c21, c22, b21, b22, b23))
        soln["w1"] = H1Value(grad=row_transform(c31, c32, b31, b32, b33))

        # Compute the driling rotation
        H21 = b21 * Jinv[0][0] + b22 * Jinv[1][0] + b23 * Jinv[2][0]
        H12 = b11 * Jinv[0][1] + b12 * Jinv[1][1] + b13 * Jinv[2][1]
        soln["theta_rot"] = H1Value(value=0.5 * (H21 - H12))

        return soln


class MITCShellTying(MITCTyingStrain):
    """
    MITC tying strains for a 3D curved shell
    """

    class PtInfo:
        def __init__(self, pt, fields):
            self.pt = pt
            self.fields = fields

    def __init__(self, ctype: CellType, degree: int = 1):
        super().__init__()

        if ctype != CellType.QUADRILATERAL:
            raise NotImplementedError("ctype != CellType.QUADRILATERAL")
        if not (degree == 1 or degree == 2):
            raise NotImplementedError("degree != 2")

        self.ctype = ctype
        self.degree = degree

        # Construct the tying point information
        self.pt_info = []
        if self.ctype == CellType.QUADRILATERAL:
            if self.degree == 1:
                for pt in [(-1, 0), (1, 0)]:
                    self._add_point(pt, ["g23"])
                for pt in [(0, -1), (0, 1)]:
                    self._add_point(pt, ["g13"])
            elif self.degree == 2:
                a = 1.0 / np.sqrt(3.0)
                b = np.sqrt(3.0 / 5.0)

                g2 = [-a, a]
                g3 = [-b, 0.0, b]

                for pt in product(g2, g3):
                    self._add_point(pt, ["g11", "g13"])
                for pt in product(g3, g2):
                    self._add_point(pt, ["g22", "g23"])
                for pt in product(g2, g2):
                    self._add_point(pt, ["g12"])

        # Set up the list of points
        self.pts = []
        for info in self.pt_info:
            self.pts.append(info.pt)

        # Set up the indices for each strain component
        index = 0
        self.field_index = {}
        for info in self.pt_info:
            for field in info.fields:
                if field in self.field_index:
                    self.field_index[field].append(index)
                else:
                    self.field_index[field] = [index]
                index += 1

        return

    def _add_point(self, pt, fields):
        self.pt_info.append(self.PtInfo(pt, fields))

    def get_tying_points(self):
        return self.pts

    def eval_tying_strains(self, idx, geo, soln):
        nx0 = geo["nx"].value
        ny0 = geo["ny"].value
        nz0 = geo["nz"].value

        x1, x2 = geo["x"].grad
        y1, y2 = geo["y"].grad
        z1, z2 = geo["z"].grad

        dx = soln["dx"].value
        dy = soln["dy"].value
        dz = soln["dz"].value

        u1, u2 = soln["u"].grad
        v1, v2 = soln["v"].grad
        w1, w2 = soln["w"].grad

        strains = []
        for field in self.pt_info[idx].fields:
            if field == "g11":
                # G11 component
                g11 = u1 * x1 + v1 * y1 + w1 * z1
                strains.append(g11)
            elif field == "g22":
                # G22 component
                g22 = u2 * x2 + v2 * y2 + w2 * z2
                strains.append(g22)
            elif field == "g12":
                # G12 component
                g12 = 0.5 * (
                    (u1 * x2 + v1 * y2 + w1 * z2) + (u2 * x1 + v2 * y1 + w2 * z1)
                )
                strains.append(g12)
            elif field == "g23":
                # G23 component
                g23 = 0.5 * (
                    (x2 * dx + y2 * dy + z2 * dz) + (nx0 * u2 + ny0 * v2 + nz0 * w2)
                )
                strains.append(g23)
            elif field == "g13":
                # G13 component
                g13 = 0.5 * (
                    (x1 * dx + y1 * dy + z1 * dz) + (nx0 * u1 + ny0 * v1 + nz0 * w1)
                )
                strains.append(g13)

        return strains

    def _lagrange_basis(self, x, nodes):
        """Evaluate 1D Lagrange basis functions at x."""
        n = len(nodes)
        N = np.ones(n)

        for i in range(n):
            for j in range(n):
                if i != j:
                    N[i] *= (x - nodes[j]) / (nodes[i] - nodes[j])

        return N

    def _get_tying_interp(self, pt):
        """Evaluate MITC tying basis functions at pt = (r, s)."""

        N11, N22, N12 = [], [], []
        N23, N13 = [], []

        if self.degree == 1:
            N23 = [0.5 * (1.0 - pt[0]), 0.5 * (1.0 + pt[0])]
            N13 = [0.5 * (1.0 - pt[1]), 0.5 * (1.0 + pt[1])]
        else:
            xi, eta = pt

            g1, _ = np.polynomial.legendre.leggauss(self.degree)
            g2, _ = np.polynomial.legendre.leggauss(self.degree + 1)

            N1_1 = self._lagrange_basis(xi, g1)
            N1_2 = self._lagrange_basis(xi, g2)
            N2_1 = self._lagrange_basis(eta, g1)
            N2_2 = self._lagrange_basis(eta, g2)

            N11 = np.outer(N1_1, N2_2).ravel()
            N22 = np.outer(N1_2, N2_1).ravel()
            N12 = np.outer(N1_1, N2_1).ravel()

            N13 = N11
            N23 = N22

        return N11, N22, N12, N13, N23

    def interp_and_transform(self, pt, geo, Jdict, soln, e):
        x1, x2 = geo["x"].grad
        y1, y2 = geo["y"].grad
        z1, z2 = geo["z"].grad

        u1, u2 = soln["u"].grad
        v1, v2 = soln["v"].grad
        w1, w2 = soln["w"].grad

        N11, N22, N12, N13, N23 = self._get_tying_interp(pt)

        # Compute the in-plane components of the shear strains
        if self.degree == 1:
            g11 = u1 * x1 + v1 * y1 + w1 * z1
            g22 = u2 * x2 + v2 * y2 + w2 * z2
            g12 = 0.5 * ((u1 * x2 + v1 * y2 + w1 * z2) + (u2 * x1 + v2 * y1 + w2 * z1))
        else:
            g11 = sum(N11[i] * e[j] for i, j in enumerate(self.field_index["g11"]))
            g22 = sum(N22[i] * e[j] for i, j in enumerate(self.field_index["g22"]))
            g12 = sum(N12[i] * e[j] for i, j in enumerate(self.field_index["g12"]))

        # Interpolate the tensorial components of the shear strains
        g23 = sum(N23[i] * e[j] for i, j in enumerate(self.field_index["g23"]))
        g13 = sum(N13[i] * e[j] for i, j in enumerate(self.field_index["g13"]))

        # Set up the full strain tensor
        G = [
            [g11, g12, g13],
            [g12, g22, g23],
            [g13, g23, 0.0],
        ]

        # Extract Jinv and fill in Jinv^{T}
        Jinv = Jdict["Jinv"]
        JinvT = [[Jinv[j][i] for j in range(3)] for i in range(3)]

        # Compute G * Jinv
        H = matmul(G, Jinv)

        # Compute E = Jinv^{T} * J
        E = matmul(JinvT, H)

        # Extract the in-planee and shear components
        ex = E[0][0]
        ey = E[1][1]
        gxy = 2.0 * E[0][1]
        gxz = 2.0 * E[0][2]
        gyz = 2.0 * E[1][2]

        out = {}
        out["ex"] = MITCStrainComponent(value=ex)
        out["ey"] = MITCStrainComponent(value=ey)
        out["gxy"] = MITCStrainComponent(value=gxy)
        out["gxz"] = MITCStrainComponent(value=gxz)
        out["gyz"] = MITCStrainComponent(value=gyz)

        return out


class MITCShell:
    def __init__(
        self,
        constitutive=None,
        E: float = 70e9,
        nu: float = 0.3,
        ks: float = 5.0 / 6.0,
        t: float = 0.01,
        penalty: float = 1e-4,
    ):
        self.E = E
        self.nu = nu
        self.ks = ks
        self.t = t
        self.penalty = penalty

        self.constitutive = constitutive
        if self.constitutive is None:
            self.constitutive = self.constitutive_default

        return

    @staticmethod
    def get_default_spaces(degree=1):
        # Set the function spaces
        H1 = FunctionSpace(
            func_space=Space.H1, degree=degree, conformity=Conformity.GLOBAL
        )
        H1c = FunctionSpace(
            func_space=Space.H1, degree=degree, conformity=Conformity.COMPONENT
        )

        # 6 DOF/node: u, v, w translations + rx, ry, rz global rotations
        soln_space = SolutionSpace(
            {"soln": {("u", "v", "w", "rx", "ry", "rz"): H1}},
        )

        # Separate spaces for the continuous x, y, z coordinates and the normals
        # that are discontinuous across components
        geo_space = SolutionSpace(
            {"geo": {("x", "y", "z"): H1}, "normals": {("nx", "ny", "nz"): H1c}},
        )

        # By default, no data space object
        data_space = SolutionSpace({})

        # Compute the local normals/weights
        output_space = SolutionSpace(
            {"out_normals": {("nx0", "ny0", "nz0", "weight"): H1c}}
        )

        return soln_space, geo_space, data_space, output_space

    def constitutive_default(self, soln, data=None, geo=None):

        G = 0.5 * self.E / (1.0 + self.nu)
        D = self.E / (1.0 - self.nu**2)

        A11 = D * self.t
        A12 = self.nu * A11
        A22 = A11
        A66 = 0.5 * A11 * (1 - self.nu)

        D11 = D * self.t**3 / 12.0
        D12 = self.nu * D11
        D22 = D11
        D66 = 0.5 * D11 * (1 - self.nu)

        As44 = self.ks * G * self.t
        As55 = As44

        # Drill penalty
        kdrill = self.t * self.E * self.penalty

        return (A11, A12, A22, A66), (D11, D12, D22, D66), (As44, As55), kdrill

    def create_element(
        self,
        name: str = "Shell",
        ctype: CellType = CellType.QUADRILATERAL,
        soln_space: SolutionSpace | None = None,
        data_space: SolutionSpace | None = None,
        formulation: Formulation = Formulation.POTENTIAL,
        integrand=None,
        degree: int = 1,
    ):

        if soln_space is None or data_space is None:
            soln, _, data, _ = MITCShell.get_default_spaces()
            if soln_space is None:
                soln_space = soln
            if data_space is None:
                data_space = data

        func_space = FunctionSpace(func_space=Space.H1, degree=degree)
        soln_basis = ShellSolnBasis(kind="input", degree=degree)
        geo_basis = NaturalShellGeoBasis(
            ["x", "y", "z", "nx", "ny", "nz"], func_space, kind="data"
        )
        quadrature = make_quadrature(soln_space, ctype)
        data_basis = make_basis(data_space, ctype, kind="data")
        mitc = MITCShellTying(ctype, degree=degree)

        test_basis = None
        if formulation == Formulation.WEAK:
            test_basis = ShellSolnBasis(kind="multiplier", degree=degree)

        if integrand is None:
            if formulation == Formulation.POTENTIAL:
                integrand = self.potential
            else:
                integrand = self.weak

        shell_obj = MITCElement(
            name,
            soln_basis,
            data_basis,
            geo_basis,
            quadrature,
            mitc,
            integrand,
            test_basis=test_basis,
        )

        return shell_obj

    def create_element_output(
        self,
        name: str = "Shell",
        ctype: CellType = CellType.QUADRILATERAL,
        soln_space: SolutionSpace | None = None,
        data_space: SolutionSpace | None = None,
        output_names: list[str] | None = None,
        quadrature=None,
        output_function=None,
        degree: int = 1,
    ):

        soln, _, data, _ = MITCShell.get_default_spaces()
        if soln_space is None:
            soln_space = soln
        if data_space is None:
            data_space = data

        func_space = FunctionSpace(func_space=Space.H1, degree=degree)
        soln_basis = ShellSolnBasis(kind="input", degree=degree)
        geo_basis = NaturalShellGeoBasis(
            ["x", "y", "z", "nx", "ny", "nz"], func_space, kind="data"
        )
        if quadrature is None:
            quadrature = make_quadrature(soln_space, ctype)
        data_basis = make_basis(data_space, ctype, kind="data")
        mitc = MITCShellTying(ctype, degree=degree)

        shell_obj = MITCElementOutput(
            name,
            soln_basis,
            data_basis,
            geo_basis,
            quadrature,
            mitc,
            output_names,
            output_function,
        )

        return shell_obj

    def create_element_field_output(
        self,
        name: str = "Shell",
        ctype: CellType = CellType.QUADRILATERAL,
        soln_space: SolutionSpace | None = None,
        data_space: SolutionSpace | None = None,
        output_space: SolutionSpace | None = None,
        output_function=None,
        degree: int = 1,
    ):

        soln, _, data, _ = MITCShell.get_default_spaces()
        if soln_space is None:
            soln_space = soln
        if data_space is None:
            data_space = data

        func_space = FunctionSpace(func_space=Space.H1, degree=degree)
        soln_basis = ShellSolnBasis(kind="input", degree=degree)
        geo_basis = NaturalShellGeoBasis(
            ["x", "y", "z", "nx", "ny", "nz"], func_space, kind="data"
        )
        data_basis = make_basis(data_space, ctype, kind="data")
        output_basis = make_basis(output_space, ctype, kind="output")
        mitc = MITCShellTying(ctype, degree=degree)

        shell_obj = MITCElementFieldOutput(
            name,
            soln_basis,
            data_basis,
            geo_basis,
            mitc,
            output_basis,
            output_function,
        )

        return shell_obj

    def potential(self, soln, data=None, geo=None):
        nx = geo["nx"].value
        ny = geo["ny"].value
        nz = geo["nz"].value

        rx = soln["rx"].value
        ry = soln["ry"].value
        rz = soln["rz"].value

        # Gradients for the bending terms
        u1x, u1y = soln["u1"].grad
        v1x, v1y = soln["v1"].grad

        # In-plane strains from MITC interpolation
        ex = soln["ex"].value
        ey = soln["ey"].value
        gxy = soln["gxy"].value

        # Shear strains from MITC interpolation
        gxz = soln["gxz"].value
        gyz = soln["gyz"].value

        kx = u1x
        ky = v1y
        kxy = u1y + v1x

        (A11, A12, A22, A66), (D11, D12, D22, D66), (As44, As55), kdrill = (
            self.constitutive(soln, data=data, geo=geo)
        )

        # Compute the in-plane energy
        Um = 0.5 * (A11 * ex**2 + 2 * A12 * ex * ey + A22 * ey**2 + A66 * gxy**2)

        # Compute the bending energy
        Ub = 0.5 * (D11 * kx**2 + 2 * D12 * kx * ky + D22 * ky**2 + D66 * kxy**2)

        # Compute the shear energy
        Us = 0.5 * (As44 * gyz**2 + As55 * gxz**2)

        # Compute the drill penalty
        theta_rot = soln["theta_rot"].value
        rot = (rx * nx + ry * ny + rz * nz) / am.sqrt(nx**2 + ny**2 + nz**2)
        Ud = 0.5 * kdrill * (rot - theta_rot) ** 2

        return Um + Ub + Us + Ud

    def weak(self, test, soln, data=None, geo=None):
        nx = geo["nx"].value
        ny = geo["ny"].value
        nz = geo["nz"].value

        rx = soln["rx"].value
        ry = soln["ry"].value
        rz = soln["rz"].value

        # Gradients for the bending terms
        u1x, u1y = soln["u1"].grad
        v1x, v1y = soln["v1"].grad

        # In-plane strains from MITC interpolation
        ex = soln["ex"].value
        ey = soln["ey"].value
        gxy = soln["gxy"].value

        # Shear strains from MITC interpolation
        gxz = soln["gxz"].value
        gyz = soln["gyz"].value

        # Drill rotation
        theta_rot = soln["theta_rot"].value

        # Test values
        rx_t = test["rx"].value
        ry_t = test["ry"].value
        rz_t = test["rz"].value

        # Gradients for the bending terms
        u1x_t, u1y_t = test["u1"].grad
        v1x_t, v1y_t = test["v1"].grad

        # In-plane strains from MITC interpolation
        ex_t = test["ex"].value
        ey_t = test["ey"].value
        gxy_t = test["gxy"].value

        # Shear strains from MITC interpolation
        gxz_t = test["gxz"].value
        gyz_t = test["gyz"].value

        # Drill rotation
        theta_rot_t = test["theta_rot"].value

        kx = u1x
        ky = v1y
        kxy = u1y + v1x

        kx_t = u1x_t
        ky_t = v1y_t
        kxy_t = u1y_t + v1x_t

        (A11, A12, A22, A66), (D11, D12, D22, D66), (As44, As55), kdrill = (
            self.constitutive(soln, data=data, geo=geo)
        )

        # Compute the in-plane energy
        Um = A11 * ex * ex_t + A12 * (ex_t * ey + ex * ey_t)
        Um = Um + A22 * ey * ey_t + A66 * gxy * gxy_t

        # Compute the bending energy
        Ub = D11 * kx * kx_t + D12 * (kx_t * ky + kx * ky_t)
        Ub = Ub + D22 * ky * ky_t + D66 * kxy * kxy_t

        # Compute the shear energy
        Us = As44 * gyz * gyz_t + As55 * gxz * gxz_t

        # Compute the drill penalty
        tmp = am.sqrt(nx**2 + ny**2 + nz**2)
        rot = (rx * nx + ry * ny + rz * nz) / tmp
        rot_t = (rx_t * nx + ry_t * ny + rz_t * nz) / tmp
        Ud = kdrill * (rot - theta_rot) * (rot_t - theta_rot_t)

        return Um + Ub + Us + Ud

    @staticmethod
    def add_shell_normals(
        problem,
        domains=None | str | list[str],
        output_space: SolutionSpace | None = None,
        degree: int = 1,
    ):

        if output_space is None:
            _, _, _, output_space = MITCShell.get_default_spaces(degree=degree)

        def local_normal(soln, data=None, geo=None):
            x1, x2 = geo["x"].grad
            y1, y2 = geo["y"].grad
            z1, z2 = geo["z"].grad

            # Cross product t1 x t2
            nx = y1 * z2 - z1 * y2
            ny = z1 * x2 - x1 * z2
            nz = x1 * y2 - y1 * x2

            # Normalize
            norm = am.sqrt(nx**2 + ny**2 + nz**2)

            nx /= norm
            ny /= norm
            nz /= norm

            return {"nx0": nx, "ny0": ny, "nz0": nz, "weight": 1.0}

        # Compute the local normals for each element
        problem.add_field_output(
            "normals", output_space, domains=domains, output_func=local_normal
        )

        return

    @staticmethod
    def set_shell_normals(model):
        """Set the output normals in the model"""
        x = model.create_vector()

        # Compute the normals as an output
        output = model.create_output_vector()
        model.compute_output(x, output)

        # Set the computed normals, with weight vector - ignore that
        # these are no longer perfectly normal because of the weighted averaging
        data = model.get_data_vector()

        nx = np.zeros_like(data["normals.nx"])
        ny = np.zeros_like(nx)
        nz = np.zeros_like(nx)

        weights = output["out_normals.weight"]
        np.divide(output["out_normals.nx0"], weights, out=nx, where=weights != 0)
        np.divide(output["out_normals.ny0"], weights, out=ny, where=weights != 0)
        np.divide(output["out_normals.nz0"], weights, out=nz, where=weights != 0)

        data["normals.nx"] = nx
        data["normals.ny"] = ny
        data["normals.nz"] = nz

        return
