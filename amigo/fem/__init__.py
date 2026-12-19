from .mesh import Mesh
from .fem import Problem, FiniteElement
from .fem_space import (
    Space,
    Conformity,
    FunctionSpace,
    SolutionSpace,
    SolutionKind,
    Formulation,
)
from .cell_types import CellType
from .basis import make_basis, ConstValue, H1Value, HdivValue
from .basis import dot_product, curl_2d, mat_vec, mat_vec_transpose
from .quadrature import make_quadrature
from .boundary_conditions import CustomOrderedBCs
from .visualization import build_grid, build_cell_grid

from .quadrature import (
    LineQuadrature,
    TriangleQuadrature,
    QuadQuadrature,
)
from .element import (
    FiniteElement,
    FiniteElementOutput,
    FiniteElementFieldOutput,
    MITCTyingStrain,
    MITCStrainComponent,
    MITCElement,
    MITCElementOutput,
    MITCElementFieldOutput,
)
from .plot_utils import plot, plot_mesh

__all__ = [
    Problem,
    Mesh,
    FiniteElement,
    FiniteElementOutput,
    FiniteElementFieldOutput,
    MITCTyingStrain,
    MITCStrainComponent,
    MITCElement,
    MITCElementOutput,
    MITCElementFieldOutput,
    Space,
    Conformity,
    FunctionSpace,
    SolutionSpace,
    SolutionKind,
    Formulation,
    ConstValue,
    H1Value,
    HdivValue,
    CellType,
    plot,
    plot_mesh,
    dot_product,
    curl_2d,
    mat_vec,
    mat_vec_transpose,
    LineQuadrature,
    TriangleQuadrature,
    QuadQuadrature,
    make_basis,
    make_quadrature,
    CustomOrderedBCs,
    build_grid,
    build_cell_grid,
]
