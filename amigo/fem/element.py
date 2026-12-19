import amigo as am
from dataclasses import dataclass
from abc import ABC, abstractmethod
from ..expressions import Expr
from .fem_space import Formulation


class FiniteElement(am.Component):
    def __init__(
        self,
        name,
        geo_basis,
        basis,
        quadrature,
        integrand,
        formulation=Formulation.POTENTIAL,
    ):
        super().__init__(name=name)

        self.geo_basis = geo_basis
        self.basis = basis
        self.quadrature = quadrature
        self.integrand = integrand
        self.formulation = formulation

        # Add the declarations
        self.geo_basis.add_declarations(self)
        for name in self.basis:
            self.basis[name].add_declarations(self)

        # Set the arguments to the compute function for each quadrature point
        self.set_args(self.quadrature.get_args())

        return

    def compute(self, **args):
        # Get the quadrature points/weight
        quad_weight, quad_point = self.quadrature.get_point(**args)

        # Evaluate the geo field and compute the transformation
        geo = self.geo_basis.eval(self, quad_point)
        Jdict = self.geo_basis.compute_transform(geo)

        # Evaluate the fields in the computational coordinates
        fields_xi = {}
        for name in self.basis:
            fields_xi[name] = self.basis[name].eval(self, quad_point)

        # Transform the fields from the computational to physical coordinates
        fields_phys = {}
        for name in self.basis:
            fields_phys[name] = self.basis[name].transform(Jdict, fields_xi[name])

        # Compute the contribution to the integrand
        weight = quad_weight * Jdict["detJ"]
        contrib = weight * self.integrand(geo=geo, **fields_phys)

        # Depending on the formulation, multiply by alpha
        if self.formulation == Formulation.WEAK:
            # Don't multiply by alpha because everything is proportional to multipliers
            return contrib
        else:
            # Multiply by alpha because this is all proportional to the objective function
            return self.alpha * contrib


class FiniteElementOutput(am.Component):
    def __init__(
        self, name, geo_basis, basis, quadrature, output_names, output_function
    ):
        super().__init__(name=name)

        self.geo_basis = geo_basis
        self.basis = basis
        self.quadrature = quadrature
        self.output_names = output_names
        self.output_function = output_function

        # Add the declarations
        self.geo_basis.add_declarations(self)
        for name in self.basis:
            self.basis[name].add_declarations(self)

        # add the output declarations, assuming scalar functions
        for name in self.output_names:
            self.add_output(name)

        # Set the arguments to the compute function for each quadrature point
        self.set_args(self.quadrature.get_args())

        return

    def compute_output(self, **args):
        # Get the quadrature points/weight
        quad_weight, quad_point = self.quadrature.get_point(**args)

        # Evaluate the geo field and compute the transformation
        geo = self.geo_basis.eval(self, quad_point)
        Jdict = self.geo_basis.compute_transform(geo)

        # Evaluate the fields in the computational coordinates
        fields_xi = {}
        for name in self.basis:
            fields_xi[name] = self.basis[name].eval(self, quad_point)

        # Transform the fields from the computational to physical coordinates
        fields_phys = {}
        for name in self.basis:
            fields_phys[name] = self.basis[name].transform(Jdict, fields_xi[name])

        # Add the contributions directly to the Lagrangian
        outputs = self.output_function(geo=geo, **fields_phys)

        for name in self.output_names:
            if name in outputs:
                detJ = Jdict["detJ"]
                self.outputs[name] = quad_weight * detJ * outputs[name]
            else:
                self.outputs[name] = 0.0
        return


class FiniteElementFieldOutput(am.Component):
    def __init__(self, name, geo_basis, basis, output_basis, output_function):
        super().__init__(name=name)

        self.geo_basis = geo_basis
        self.basis = basis
        self.output_basis = output_basis
        self.output_function = output_function

        # Add the declarations
        self.geo_basis.add_declarations(self)
        for name in self.basis:
            self.basis[name].add_declarations(self)

        # add the output declarations, assuming scalar functions
        self.output_basis.add_declarations(self)

        # Set the arguments to the compute function for each quadrature point
        args = []
        for n in range(len(self.output_basis.basis[0].layout.pts)):
            args.append({"n": n})
        self.set_args(args)

        return

    def compute_output(self, n=None):
        point = self.output_basis.basis[0].layout.pts[n]

        # Evaluate the geo field and compute the transformation
        geo = self.geo_basis.eval(self, point)
        Jdict = self.geo_basis.compute_transform(geo)

        # Evaluate the fields in the computational coordinates
        fields_xi = {}
        for name in self.basis:
            fields_xi[name] = self.basis[name].eval(self, point)

        # Transform the fields from the computational to physical coordinates
        fields_phys = {}
        for name in self.basis:
            fields_phys[name] = self.basis[name].transform(Jdict, fields_xi[name])

        # Add the contributions directly to the Lagrangian
        outputs = self.output_function(geo=geo, **fields_phys)

        for name in outputs:
            self.outputs[f"{name}{n}"] = outputs[name]

        return


@dataclass
class MITCStrainComponent:
    value: Expr | None = None


class MITCTyingStrain(ABC):
    @abstractmethod
    def get_tying_points(self):
        """Return all the tying points within the element"""
        pass

    @abstractmethod
    def eval_tying_strains(self, index, geo, soln):
        """Evaluate covariant strain components at a tying point"""
        return []

    @abstractmethod
    def interp_and_transform(self, pt, geo, Jinv, soln, tying_strains):
        """Interpolate and transform the tying strain"""
        return {}


class MITCElement(FiniteElement):
    def __init__(
        self, name, geo_basis, soln_basis, other_basis, quadrature, mitc, integrand
    ):
        if not isinstance(mitc, MITCTyingStrain):
            raise ValueError("MITCElement requires instance of MITCTyingStrain")

        basis = [b for b in soln_basis]
        basis.extend([b for b in other_basis])

        super().__init__(name, geo_basis, basis, quadrature, integrand)
        self.soln_basis = soln_basis
        self.other_basis = other_basis
        self.mitc = mitc

    def compute(self, **args):
        # Compute the tensorial strain components at tying points
        tensorial_strains = {}
        for name in self.soln_basis:
            tensorial_strains[name] = []
            for index, pt in enumerate(self.mitc.get_tying_points()):
                soln_xi = self.soln_basis[name].eval(self, pt)
                geo = self.geo_basis.eval(self, pt)

                # Append the tying strain
                tensorial_strains[name].extend(
                    self.mitc.eval_tying_strains(index, geo, soln_xi)
                )

        # Now get the quadrature point
        quad_weight, quad_point = self.quadrature.get_point(**args)

        # Evaluate the geo field and compute the transformation
        geo = self.geo_basis.eval(self, quad_point)
        Jdict = self.geo_basis.compute_transform(geo)

        # Evaluate the solution fields/data fields (u)
        fields_xi = {}
        for name, basis in self.basis.items():
            fields_xi[name] = basis.eval(self, quad_point)

        fields_phys = {}
        for name, basis in self.basis.items():
            fields_phys[name] = self.data_basis.transform(Jdict, data_xi)

        # Add the interpolated tying strains
        soln_phys.update(
            self.mitc.interp_and_transform(
                quad_point, geo, Jdict, soln_xi, tensorial_strains
            )
        )

        if self.test_basis is not None:
            # Transform the test space derivatives into the physical space
            test_phys = self.test_basis.transform(Jdict, test_xi)

            # Add the interpolated tying strains
            test_phys.update(
                self.mitc.interp_and_transform(
                    quad_point, geo, Jdict, test_xi, tensorial_strains
                )
            )

            # Don't add the alpha coefficient - this will all be proportaional to the
            # multipliers through the test function
            detJ = Jdict["detJ"]
            weight = quad_weight * detJ
            return weight * self.integrand(
                test_phys, soln_phys, data=data_phys, geo=geo
            )
        else:
            # Add the contributions directly to the Lagrangian
            detJ = Jdict["detJ"]
            weight = self.alpha * quad_weight * detJ
            return weight * self.integrand(soln_phys, data=data_phys, geo=geo)


class MITCElementOutput(FiniteElementOutput):
    def __init__(
        self,
        name,
        soln_basis,
        data_basis,
        geo_basis,
        quadrature,
        mitc,
        output_names,
        output_function,
    ):
        if not isinstance(mitc, MITCTyingStrain):
            raise ValueError("MITCElement requires instance of MITCTyingStrain")

        super().__init__(
            name,
            soln_basis,
            data_basis,
            geo_basis,
            quadrature,
            output_names,
            output_function,
        )
        self.mitc = mitc

        return

    def compute_output(self, **args):
        # Compute the tensorial strain components at tying points
        tensorial_strains = []
        for index, pt in enumerate(self.mitc.get_tying_points()):
            soln_xi = self.soln_basis.eval(self, pt)
            geo = self.geo_basis.eval(self, pt)

            # Append the tying strain
            tensorial_strains.extend(self.mitc.eval_tying_strains(index, geo, soln_xi))

        # Now get the quadrature point
        quad_weight, quad_point = self.quadrature.get_point(**args)

        # Evaluate the solution fields/data fields (u)
        soln_xi = self.soln_basis.eval(self, quad_point)
        data_xi = None
        if self.data_basis is not None:
            data_xi = self.data_basis.eval(self, quad_point)
        geo = self.geo_basis.eval(self, quad_point)

        # Perform the mapping from computational to physical coordinates (u)
        Jdict = self.geo_basis.compute_transform(geo)
        soln_phys = self.soln_basis.transform(Jdict, soln_xi)
        data_phys = None
        if self.data_basis is not None:
            data_phys = self.data_basis.transform(Jdict, data_xi)

        # Add to the physics
        soln_phys.update(
            self.mitc.interp_and_transform(
                quad_point, geo, Jdict, soln_xi, tensorial_strains
            )
        )

        # Add the contributions directly to the Lagrangian
        outputs = self.output_function(soln_phys, data=data_phys, geo=geo)

        for name in self.output_names:
            if name in outputs:
                detJ = Jdict["detJ"]
                self.outputs[name] = quad_weight * detJ * outputs[name]
            else:
                self.outputs[name] = 0.0
        return


class MITCElementFieldOutput(FiniteElementFieldOutput):
    def __init__(
        self,
        name,
        soln_basis,
        data_basis,
        geo_basis,
        mitc,
        output_basis,
        output_function,
    ):
        if not isinstance(mitc, MITCTyingStrain):
            raise ValueError("MITCElement requires instance of MITCTyingStrain")

        super().__init__(
            name,
            soln_basis,
            data_basis,
            geo_basis,
            output_basis,
            output_function,
        )
        self.mitc = mitc

        return

    def compute_output(self, n=None):
        point = self.output_basis.basis[0].layout.pts[n]

        # Compute the tensorial strain components at tying points
        tensorial_strains = []
        for index, pt in enumerate(self.mitc.get_tying_points()):
            soln_xi = self.soln_basis.eval(self, pt)
            geo = self.geo_basis.eval(self, pt)

            # Append the tying strain
            tensorial_strains.extend(self.mitc.eval_tying_strains(index, geo, soln_xi))

        # Evaluate the solution fields/data fields (u)
        soln_xi = self.soln_basis.eval(self, point)
        data_xi = None
        if self.data_basis is not None:
            data_xi = self.data_basis.eval(self, point)
        geo = self.geo_basis.eval(self, point)

        # Perform the mapping from computational to physical coordinates (u)
        Jdict = self.geo_basis.compute_transform(geo)
        soln_phys = self.soln_basis.transform(Jdict, soln_xi)
        data_phys = None
        if self.data_basis is not None:
            data_phys = self.data_basis.transform(Jdict, data_xi)

        # Add to the physics
        soln_phys.update(
            self.mitc.interp_and_transform(
                point, geo, Jdict, soln_xi, tensorial_strains
            )
        )

        # Add the contributions directly to the Lagrangian
        outputs = self.output_function(soln_phys, data=data_phys, geo=geo)

        for name in outputs:
            self.outputs[f"{name}{n}"] = outputs[name]

        return
