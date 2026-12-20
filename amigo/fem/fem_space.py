from dataclasses import dataclass
from enum import Enum, auto


class Space(Enum):
    H1 = auto()
    L2 = auto()
    HDIV = auto()
    HCURL = auto()
    CONST = auto()


class Conformity(Enum):
    GLOBAL = auto()
    COMPONENT = auto()


class Formulation(Enum):
    POTENTIAL = auto()
    WEAK = auto()


class SolutionKind(Enum):
    INPUT = auto()
    CONSTRAINT = auto()
    DATA = auto()
    OUTPUT = auto()


@dataclass(frozen=True)
class FunctionSpace:
    func_space: Space
    degree: int = 1
    conformity: Conformity = Conformity.GLOBAL
    lower: float | None = None
    upper: float | None = None


class SolutionSpace:
    def __init__(
        self,
        mapping: dict,
        degree: int = 1,
        domains: list[str] | None = None,
        kind: SolutionKind = SolutionKind.INPUT,
    ):
        """
        Build a solution space with specified degree over the given domains.

        If no domain is specified, domains=None, the entire domain is assumed.

        mapping is a dictionary of

        mapping[component_name] = {("field_name1", "field_name") : space}
        """
        self._space_mapping = {
            "H1": Space.H1,
            "L2": Space.L2,
            "H(div)": Space.HDIV,
            "H(curl)": Space.HCURL,
            "const": Space.CONST,
        }

        self.domains = domains
        self.kind = kind

        # Normalized component specification
        self.mapping = {}

        # Fields to spaces and fields to component names
        self.field_spaces = {}
        self.field_comp_names = {}

        # Keep track of the spaces
        self.spaces = []

        # Canonical variable name -> alias
        self.aliases = {}
        self.inverse = {}

        for comp_name, specification in mapping.items():
            if len(specification) == 0:
                raise ValueError(f"Empty specification for {comp_name}")
            elif len(specification) > 1:
                raise ValueError(f"Overspecification for {comp_name}")

            [(names, space)] = specification.items()

            # Normalize the variable names
            if isinstance(names, str):
                names = (names,)
            elif not isinstance(names, tuple):
                raise TypeError("Expected a variable name or tuple of names")

            if not names:
                raise ValueError(f"No variable names specified for {comp_name}")

            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate names specified for {comp_name}")

            # Normalize the function space
            if isinstance(space, Space):
                space = FunctionSpace(space, degree=degree)
            elif isinstance(space, str):
                try:
                    space = FunctionSpace(self._space_mapping[space], degree=degree)
                except KeyError:
                    raise ValueError(f"Unknown function space '{space}'") from None
            elif not isinstance(space, FunctionSpace):
                raise TypeError(
                    f"Expected FunctionSpace, Space or str, " f"got {type(space)}"
                )

            # Store the normalized component specification
            self.mapping[comp_name] = {names: space}

            # Append to the set of spaces
            self.spaces.append(space)

            # Add the field specification
            for name in names:
                if not isinstance(name, str) or not name:
                    raise ValueError(f"Invalid variable name: {name!r}")

                if name in self.field_spaces:
                    raise ValueError(f"Duplicate variable name '{name}'")

                self.field_spaces[name] = space
                self.field_comp_names[name] = comp_name

            # Make a unique set of spaces
            self.spaces = list(set(self.spaces))

    def create_test_space(self, prefix: str = "res_") -> "SolutionSpace":
        """
        Create a corresponding Galerkin test space.

        The test space uses the same function spaces, component
        groupings and domains as the original solution space.

        Test variables are assigned prefixed canonical names,
        with the original variable names available as aliases.
        """
        if self.kind != SolutionKind.INPUT:
            raise ValueError("Input space must be of kind SolutionKind.INPUT")

        mapping = {}
        aliases = {}

        for comp_name, specification in self.mapping.items():
            [(names, space)] = specification.items()

            test_names = tuple(prefix + name for name in names)
            mapping[prefix + comp_name] = {test_names: space}
            aliases.update(zip(names, test_names))

        domains = None if self.domains is None else self.domains.copy()
        kind = SolutionKind.CONSTRAINT
        test_space = SolutionSpace(mapping, domains=domains, kind=kind)

        for alias, name in aliases.items():
            test_space.add_alias(alias, name)

        return test_space

    def add_alias(self, alias: str, name: str):
        """Add an alias for a canonical variable name."""
        if name not in self.field_spaces:
            raise ValueError(f"Unknown variable name '{name}'")

        if alias == name:
            return

        if alias in self.field_spaces:
            raise ValueError(f"Alias '{alias}' conflicts with a variable name")

        if alias in self.aliases and self.aliases[alias] != name:
            raise ValueError(f"Alias '{alias}' is already defined")

        self.aliases[name] = alias
        self.inverse[alias] = name

    def resolve_names(
        self, alias: str | list[str] | tuple[str]
    ) -> str | list[str] | tuple[str]:
        """Try to resolve an alias - if no alias -> name mapping exits, return None"""
        if isinstance(alias, str):
            return self.inverse.get(alias, None)
        elif isinstance(alias, (list, tuple)):
            return type(alias)(self.inverse.get(item, None) for item in alias)
        else:
            raise ValueError

    def alias_names(
        self, names: str | list[str] | tuple[str]
    ) -> str | list[str] | tuple[str]:
        """Given a cannonical variable name, find its alias - if no alias exists, return the original name"""
        if isinstance(names, str):
            return self.aliases.get(names, names)
        elif isinstance(names, (list, tuple)):
            return type(names)(self.aliases.get(item, item) for item in names)
        else:
            raise ValueError

    def get_domains(self):
        """Get the domains where the object is defined."""
        return self.domains

    def get_component_names(self):
        """Return a list of the component names"""
        return list(self.mapping)

    def get_fields_and_space(self, comp_name: str):
        """Get the type of space associated with the component name"""
        if comp_name in self.mapping:
            [(names, space)] = self.mapping[comp_name].items()
            return names, space
        else:
            raise ValueError("Component name not defined in this SolutionSpace")

    def get_spaces(self):
        """Get a list of all the spaces"""
        return self.spaces

    def get_space(self, name: str):
        """Get the function space associated with a variable."""
        return self.field_spaces.get(name)

    def get_component_name(self, name: str):
        """Get the component name associated with a variable."""
        return self.field_comp_names.get(name)
