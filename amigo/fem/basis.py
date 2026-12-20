import amigo as am
import numpy as np
from dataclasses import dataclass
from .fem_space import Space, SolutionSpace, SolutionKind
from .cell_types import CellType
from .vandermonde import Vandermonde1D, Vandermonde2D, VecVandermonde2D
from .fem_space import FunctionSpace
from .cell_types import CellType, DofLayout
from ..expressions import Expr


def dot_product(x, y, n=1):
    val = x[0] * y[0]
    for i in range(1, n):
        val = val + x[i] * y[i]
    return val


def triple_product(d, x, y, n=1):
    val = d[0] * x[0] * y[0]
    for i in range(1, n):
        val = val + d[i] * x[i] * y[i]
    return val


def curl_2d(x, y, n=1):
    return x[0] * y[1] - x[1] * y[0]


def mat_vec(A, x, m=1, n=1):
    return [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]]


def mat_vec_transpose(A, x, m=1, n=1):
    return [A[0][0] * x[0] + A[1][0] * x[1], A[0][1] * x[0] + A[1][1] * x[1]]


@dataclass
class ConstValue:
    value: Expr | None = None


@dataclass
class H1Value:
    value: Expr | None = None
    grad: list[Expr] | None = None


@dataclass
class HdivValue:
    vec: list[Expr] | None = None
    div: Expr | None = None


class Basis:
    def __init__(
        self,
        names: str | list[str],
        aliases: str | list[str],
        space: FunctionSpace,
        layout: DofLayout,
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        if isinstance(names, (list, tuple)):
            self.names = names
        elif isinstance(names, str):
            self.names = [names]

        if isinstance(aliases, (list, tuple)):
            self.aliases = aliases
        elif isinstance(names, str):
            self.aliases = [aliases]

        if len(self.names) != len(self.aliases):
            raise ValueError("Length of names and aliases must be the same")

        self.space = space
        self.layout = layout
        self.kind = kind

    def add_declarations(self, comp):
        """Add the declarations to the component"""

        ndof = self.layout.ndof

        kwargs = {}
        if self.space.lower is not None:
            kwargs["lower"] = (self.space.lower,) * ndof
        if self.space.upper is not None:
            kwargs["upper"] = (self.space.upper,) * ndof

        if self.kind == SolutionKind.INPUT:
            for name in self.names:
                comp.add_input(name, shape=(ndof,), **kwargs)
        elif self.kind == SolutionKind.DATA:
            for name in self.names:
                comp.add_data(name, shape=(ndof,), **kwargs)
        elif self.kind == SolutionKind.CONSTRAINT:
            for name in self.names:
                comp.add_constraint(name, shape=(ndof,), **kwargs)
        elif self.kind == SolutionKind.OUTPUT:
            for name in self.names:
                for dim in range(ndof):
                    comp.add_output(f"{name}{dim}", **kwargs)


class ConstantBasis(Basis):
    def __init__(self, names, aliases, space, kind: SolutionKind = SolutionKind.INPUT):

        layout = DofLayout(ref_cell=CellType.POINT, space=space, pts=([0.0]))
        super().__init__(names, aliases, space, layout=layout, kind=kind)

    def transform(self, Jdict, orig):
        soln = {}
        for name in self.names:
            value = orig[name].value
            soln[name] = ConstValue(value=value)
        return soln

    def eval(self, comp, pt):
        soln = {}
        for name, alias in zip(self.names, self.aliases):
            if self.kind == SolutionKind.INPUT:
                u = comp.inputs[name]
            elif self.kind == SolutionKind.DATA:
                u = comp.data[name]
            elif self.kind == SolutionKind.CONSTRAINT:
                u = comp.constraints.get_multipliers()[name]

            soln[alias] = ConstValue(value=u[0])

        return soln


class LagrangeBasis1D(Basis):
    def __init__(
        self,
        names: list[str],
        aliases: list[str],
        space: FunctionSpace,
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        if not (space.func_space is Space.H1 or space.func_space is Space.L2):
            raise ValueError("Space must be H1 or L2")
        layout = DofLayout.make_layout(space, CellType.SEGMENT)
        super().__init__(names, aliases, space, layout, kind=kind)

        self.vand = Vandermonde1D(space.degree, layout.pts)

    def transform(self, Jdict, orig):
        soln = {}
        for alias in self.aliases:
            value = orig[alias].value
            grad = orig[alias].grad
            soln[alias] = H1Value(value=value, grad=[Jdict["Jinv"] * grad[0]])

        return soln

    def compute_transform(self, geo):
        if "x" not in geo or "y" not in geo:
            raise ValueError("Coordinates not defined")

        x_xi = geo["x"].grad[0]
        y_xi = geo["y"].grad[0]

        detJ = am.sqrt(x_xi**2 + y_xi**2)
        Jinv = 1.0 / detJ
        J = detJ

        return {"detJ": detJ, "J": J, "Jinv": Jinv}

    def eval(self, comp, pt):
        xi = pt[0]

        # Evaluate the monomials
        N = self.vand.eval_basis(xi)
        Nx = self.vand.eval_basis_grad(xi)

        soln = {}
        ndof = self.layout.ndof
        for name, alias in zip(self.names, self.aliases):
            if self.kind == SolutionKind.INPUT:
                u = comp.inputs[name]
            elif self.kind == SolutionKind.DATA:
                u = comp.data[name]
            elif self.kind == SolutionKind.CONSTRAINT:
                u = comp.constraints.get_multipliers()[name]

            soln[alias] = H1Value(
                value=dot_product(u, N, n=ndof), grad=[dot_product(u, Nx, n=ndof)]
            )

        return soln


class LagrangeBasis2D(Basis):
    def __init__(
        self,
        names: list[str],
        aliases: list[str],
        space: FunctionSpace,
        layout: DofLayout,
        exps: tuple[tuple[int]],
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        super().__init__(names, aliases, space, layout, kind=kind)
        self.vand = Vandermonde2D(layout.ndof, exps, layout.pts)
        return

    def eval(self, comp, pt):
        xi = pt[0]
        eta = pt[1]

        # Evaluate the monomials
        N = self.vand.eval_basis(xi, eta)

        # Evaluate the derivatives of the monomials
        Nxi, Neta = self.vand.eval_basis_grad(xi, eta)

        soln = {}
        ndof = self.layout.ndof
        for name, alias in zip(self.names, self.aliases):
            if self.kind == SolutionKind.INPUT:
                u = comp.inputs[name]
            elif self.kind == SolutionKind.DATA:
                u = comp.data[name]
            elif self.kind == SolutionKind.CONSTRAINT:
                u = comp.constraints.get_multipliers()[name]

            soln[alias] = H1Value(
                value=dot_product(u, N, n=ndof),
                grad=[dot_product(u, Nxi, n=ndof), dot_product(u, Neta, n=ndof)],
            )

        return soln

    def transform(self, Jdict, orig):
        soln = {}
        for alias in self.aliases:
            value = orig[alias].value
            grad = orig[alias].grad
            soln[alias] = H1Value(
                value=value, grad=mat_vec_transpose(Jdict["Jinv"], grad, n=2, m=2)
            )

        return soln

    def compute_transform(self, geo):
        if "x" not in geo or "y" not in geo:
            raise ValueError("Coordinates not defined")

        x_xi, x_eta = geo["x"].grad
        y_xi, y_eta = geo["y"].grad

        detJ = x_xi * y_eta - x_eta * y_xi
        J = [[x_xi, x_eta], [y_xi, y_eta]]
        inv = 1.0 / detJ
        Jinv = [[y_eta * inv, -x_eta * inv], [-y_xi * inv, x_xi * inv]]

        return {"detJ": detJ, "J": J, "Jinv": Jinv}


class TriangleLagrangeBasis(LagrangeBasis2D):
    def __init__(
        self,
        names: list[str],
        aliases: list[str],
        space: FunctionSpace,
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        if not (space.func_space is Space.H1 or space.func_space is Space.L2):
            raise ValueError("Space must be H1 or L2")
        layout = DofLayout.make_layout(space, CellType.TRIANGLE)
        exps = self._get_monomial_exponents(space.degree)

        super().__init__(names, aliases, space, layout, exps, kind=kind)
        return

    def _get_monomial_exponents(self, p):
        exps = []
        for i in range(p + 1):
            for j in range(p + 1 - i):
                exps.append((i, j))
        return exps


class QuadLagrangeBasis(LagrangeBasis2D):
    def __init__(
        self,
        names: list[str],
        aliases: list[str],
        space: FunctionSpace,
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        if not (space.func_space is Space.H1 or space.func_space is Space.L2):
            raise ValueError("Space must be H1 or L2")
        layout = DofLayout.make_layout(space, CellType.QUADRILATERAL)
        exps = self._get_monomial_exponents(space.degree)
        super().__init__(names, aliases, space, layout, exps, kind=kind)

        return

    def _get_monomial_exponents(self, p):
        exps = []
        for j in range(p + 1):
            for i in range(p + 1):
                exps.append((i, j))
        return exps


class RTBasis2D(Basis):
    def __init__(
        self,
        names: list[str],
        aliases: list[str],
        space: FunctionSpace,
        layout: DofLayout,
        uexps: tuple[tuple[int]],
        vexps: tuple[tuple[int]],
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        super().__init__(names, aliases, space, layout, kind=kind)
        self.vand = VecVandermonde2D(layout.ndof, uexps, vexps, layout.pts, layout.dirs)
        return

    def add_declarations(self, comp):
        """Add the declarations to the component"""

        ndof = self.layout.ndof

        kwargs = {}
        if self.space.lower is not None:
            kwargs["lower"] = ((self.space.lower, self.space.lower),) * ndof
        if self.space.upper is not None:
            kwargs["upper"] = ((self.space.upper, self.space.upper),) * ndof

        if self.kind == SolutionKind.INPUT:
            for name in self.names:
                comp.add_input(name, shape=(2, ndof), **kwargs)
        elif self.kind == SolutionKind.DATA:
            for name in self.names:
                comp.add_data(name, shape=(2, ndof), **kwargs)
        elif self.kind == SolutionKind.CONSTRAINT:
            for name in self.names:
                comp.add_constraint(name, shape=(2, ndof), **kwargs)

        comp.add_data("hdiv_signs", shape=(ndof,))

    def eval(self, comp, pt):
        xi = pt[0]
        eta = pt[1]

        # Evaluate the monomials
        N = self.vand.eval_basis(xi, eta)

        # Evaluate the derivatives of the monomials
        Nxi, Neta = self.vand.eval_basis_grad(xi, eta)

        soln = {}
        d = comp.data["hdiv_signs"]
        ndof = self.layout.ndof
        for name, alias in zip(self.names, self.aliases):
            if self.kind == SolutionKind.INPUT:
                u = comp.inputs[name]
            elif self.kind == SolutionKind.DATA:
                u = comp.data[name]
            elif self.kind == SolutionKind.CONSTRAINT:
                u = comp.constraints.get_multipliers()[name]

            vx = d[0] * N[0, 0] * u[0, 0]
            vy = d[0] * N[1, 0] * u[1, 0]
            div = d[0] * (Nxi[0, 0] * u[0, 0] + Neta[1, 0] * u[0, 0])

            for i in range(1, ndof):
                vx = vx + d[i] * N[0, i] * u[0, i]
                vy = vy + d[i] * N[1, i] * u[1, i]
                div = div + d[i] * (Nxi[0, i] * u[0, i] + Neta[1, i] * u[0, i])

            soln[alias] = HdivValue(vec=[vx, vy], div=div)

        return soln

    def transform(self, Jdict, orig):
        soln = {}
        for alias in self.aliases:
            vec = orig[alias].vec
            div = orig[alias].div
            detJ = Jdict["detJ"]
            J = Jdict["J"]
            vx = (J[0][0] * vec[0] + J[0][1] * vec[1]) / detJ
            vy = (J[1][0] * vec[0] + J[1][1] * vec[1]) / detJ
            soln[alias] = HdivValue(vec=[vx, vy], div=div / detJ)

        return soln

    def compute_transform(self, geo):
        if "x" not in geo or "y" not in geo:
            raise ValueError("Coordinates not defined")

        x_xi, x_eta = geo["x"].grad
        y_xi, y_eta = geo["y"].grad

        detJ = x_xi * y_eta - x_eta * y_xi
        J = [[x_xi, x_eta], [y_xi, y_eta]]
        inv = 1.0 / detJ
        Jinv = [[y_eta * inv, -x_eta * inv], [-y_xi * inv, x_xi * inv]]

        return {"detJ": detJ, "J": J, "Jinv": Jinv}


class QuadRTBasis(RTBasis2D):
    def __init__(
        self,
        names: list[str],
        aliases: list[str],
        space: FunctionSpace,
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        if not space.func_space is Space.HDIV:
            raise ValueError("Space must be H(div)")
        if space.degree == 1:
            uexps = [(0, 0), (-1, -1), (1, 0), (0, 0)]
            vexps = [(-1, -1), (0, 0), (-1, -1), (0, 1)]
        elif space.degree == 2:
            uexps = []
            vexps = []
        else:
            raise ValueError(f"Degree {space.degree} must be <= 2")

        layout = DofLayout.make_layout(space, CellType.QUADRILATERAL)
        super().__init__(names, aliases, space, layout, uexps, vexps, kind=kind)
        return


class TriangleRTBasis(RTBasis2D):
    def __init__(
        self,
        names: list[str],
        aliases: list[str],
        space: FunctionSpace,
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        if not space.func_space is Space.HDIV:
            raise ValueError("Space must be H(div)")
        if space.degree == 1:
            uexps = [(0, 0), (-1, -1), (1, 0)]
            vexps = [(-1, -1), (0, 0), (0, 1)]
        elif space.degree == 2:
            uexps = [
                (0, 0),
                (-1, -1),
                (1, 0),
                (-1, -1),
                (0, 1),
                (-1, -1),
                (2, 0),
                (1, 1),
            ]
            vexps = [
                (-1, -1),
                (0, 0),
                (-1, -1),
                (1, 0),
                (-1, -1),
                (0, 1),
                (1, 1),
                (0, 2),
            ]
        else:
            raise ValueError(f"Degree {space.degree} must be <= 2")

        layout = DofLayout.make_layout(space, CellType.TRIANGLE)
        super().__init__(names, aliases, space, layout, uexps, vexps, kind=kind)
        return


class BasisCollection:
    def __init__(self, basis=[]):
        self.basis = basis

    def add_declarations(self, comp):
        for basis in self.basis:
            basis.add_declarations(comp)

    def eval(self, comp, pt):
        soln = {}
        for basis in self.basis:
            soln.update(basis.eval(comp, pt))
        return soln

    def transform(self, Jdict, orig):
        soln = {}
        for basis in self.basis:
            soln.update(basis.transform(Jdict, orig))
        return soln

    def compute_transform(self, geo):
        return self.basis[0].compute_transform(geo)


def make_basis(solution_space: SolutionSpace, cell_type: CellType) -> BasisCollection:
    objs = []

    # Get the kind of variable from the solution
    kind = solution_space.kind

    # Create the basis collections
    for comp_name in solution_space.get_component_names():
        names, space = solution_space.get_fields_and_space(comp_name)
        aliases = solution_space.alias_names(names)

        obj = None
        if space.func_space == Space.CONST:
            obj = ConstantBasis(names, aliases, space, kind=kind)
        elif space.func_space == Space.H1 or space.func_space == Space.L2:
            if cell_type == CellType.SEGMENT:
                obj = LagrangeBasis1D(names, aliases, space, kind=kind)
            elif cell_type == CellType.TRIANGLE:
                obj = TriangleLagrangeBasis(names, aliases, space, kind=kind)
            elif cell_type == CellType.QUADRILATERAL:
                obj = QuadLagrangeBasis(names, aliases, space, kind=kind)
            else:
                raise NotImplementedError
        elif space.func_space == Space.HDIV:
            if cell_type == CellType.TRIANGLE:
                obj = TriangleRTBasis(names, aliases, space, kind=kind)
            elif cell_type == CellType.QUADRILATERAL:
                obj = QuadRTBasis(names, aliases, space, kind=kind)
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError

        objs.append(obj)

    return BasisCollection(objs)
