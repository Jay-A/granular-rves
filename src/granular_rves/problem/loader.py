"""Load simulation problem definitions from YAML configuration files.

This module translates an external YAML problem specification into the
structured :class:`~granular_rves.problem.definition.ProblemDefinition`
used by the simulation framework.

The loader is responsible only for configuration parsing and construction
of problem-definition objects. It does not perform geometry construction,
mesh generation, numerical assembly, or simulation.
"""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from granular_rves.mechanics.rigid_body import RigidBodyConstraintMode
from granular_rves.mechanics.definitions import (
    BalanceDefinition,
    BalanceLawDefinition,
    KinematicsDefinition,
    MechanicsDefinition,
    MaterialDefinition,
)
from granular_rves.problem.definition import (
    BodyDefinition,
    DiscretizationDefinition,
    MotionDefinition,
    MassPropertiesDefinition,
    BoundaryConditionDefinition,
    ContactDefinition,
    ContactPairDefinition,
    LoadingDefinition,
    NonlinearSolverDefinition,
    OutputDefinition,
    ParaViewOutputDefinition,
    ProblemDefinition,
    ReactionDefinition,
    RigidBodyConstraintDefinition,
    SolverDefinition,
)
from granular_rves.problem.geometry.factory import create_geometry
from granular_rves.problem.geometry.definition import (
    GeometryDefinition,
    RegionDefinition,
)


def load_problem(path: str | Path) -> ProblemDefinition:
    """Load a simulation problem definition from a YAML file.

    Parameters
    ----------
    path
        Path to the YAML problem-definition file.

    Returns
    -------
    ProblemDefinition
        Structured representation of the configured simulation problem.

    Raises
    ------
    FileNotFoundError
        If the specified YAML file does not exist.
    ValueError
        If the YAML document does not contain the required problem
        definition fields or contains an unsupported configuration.
    yaml.YAMLError
        If the YAML file cannot be parsed.

    Examples
    --------
    Load a problem definition from a YAML file::

        problem = load_problem("examples/example.yaml")

    A :class:`pathlib.Path` may also be supplied::

        problem = load_problem(Path("examples/example.yaml"))

    Notes
    -----
    The loader constructs declarative problem-definition objects only.
    Geometry construction, mesh generation, numerical assembly, and
    simulation execution are handled by downstream components.
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("Problem definition must be a YAML mapping.")

    return _build_problem_definition(data)


def _build_problem_definition(
    data: dict[str, Any],
) -> ProblemDefinition:
    """Construct a problem definition from parsed YAML data."""
    required_sections = (
        "name",
        "analysis",
        "bodies",
        "mechanics",
        "loading",
        "output",
    )
    for section in required_sections:
        if section not in data:
            raise ValueError(
                f"Missing required problem section: {section!r}."
            )

    analysis_data = data["analysis"]
    bodies_data = data["bodies"]
    mechanics_data = data["mechanics"]
    boundary_data = data.get("boundary_conditions", [])
    loading_data = data["loading"]
    output_data = data["output"]

    if not isinstance(analysis_data, dict):
        raise ValueError("analysis must be a YAML mapping.")
    if not isinstance(bodies_data, dict):
        raise ValueError("bodies must be a YAML mapping.")
    if not bodies_data:
        raise ValueError("bodies must contain at least one body.")
    if not isinstance(mechanics_data, dict):
        raise ValueError("mechanics must be a YAML mapping.")

    bodies = {}
    for body_name, body_data in bodies_data.items():
        if not isinstance(body_name, str) or not body_name.strip():
            raise ValueError("Body names must be non-empty strings.")
        bodies[body_name] = _build_body(body_data, body_name)

    mechanics = _build_mechanics(mechanics_data)
    boundary_conditions = _build_boundary_conditions(boundary_data)
    contact = _build_contact(data.get("contact"))
    constraints = _build_constraints(data.get("constraints"))
    solver = _build_solver(data.get("solver"))
    loading = _build_loading(loading_data)

    _validate_boundary_references(
        bodies=bodies,
        boundary_conditions=boundary_conditions,
        constraints=constraints,
        loading=loading,
        contact=contact,
    )

    if not isinstance(output_data, dict):
        raise ValueError("output must be a YAML mapping.")

    try:
        output_directory = output_data["directory"]
    except KeyError as exc:
        raise ValueError(
            f"Missing required output field: {exc.args[0]!r}."
        ) from exc

    try:
        analysis_type = analysis_data["type"]
    except KeyError as exc:
        raise ValueError(
            f"Missing required analysis field: {exc.args[0]!r}."
        ) from exc

    reaction_definitions = tuple(
        ReactionDefinition(
            name=str(reaction["name"]),
            participant=str(reaction["participant"]),
            component=str(reaction["component"]),
        )
        for reaction in output_data.get("reactions", [])
    )

    paraview_data = output_data.get("paraview")
    if not isinstance(paraview_data, dict):
        raise ValueError("output.paraview must be a YAML mapping.")
    if "enabled" not in paraview_data:
        raise ValueError("Missing required output.paraview field: 'enabled'.")
    if type(paraview_data["enabled"]) is not bool:
        raise ValueError("output.paraview.enabled must be a boolean.")
    if "fields" not in paraview_data:
        raise ValueError("Missing required output.paraview field: 'fields'.")

    fields = paraview_data["fields"]
    if not isinstance(fields, list):
        raise ValueError("output.paraview.fields must be a list.")
    if any(not isinstance(name, str) or not name.strip() for name in fields):
        raise ValueError(
            "Every output.paraview.fields entry must be a non-empty string."
        )
    if len(fields) != len(set(fields)):
        raise ValueError("output.paraview.fields must not contain duplicates.")

    paraview = ParaViewOutputDefinition(
        enabled=paraview_data["enabled"],
        fields=tuple(fields),
    )

    return ProblemDefinition(
        name=str(data["name"]),
        analysis=str(analysis_type),
        bodies=bodies,
        mechanics=mechanics,
        boundary_conditions=boundary_conditions,
        constraints=constraints,
        loading=loading,
        output=OutputDefinition(
            directory=str(output_directory),
            paraview=paraview,
            reaction_history=bool(output_data.get("reaction_history", False)),
            reactions=reaction_definitions,
        ),
        solver=solver,
        contact=contact,
    )


def _validate_body_region_reference(
    body_name: str,
    region_name: str,
    bodies: dict[str, BodyDefinition],
    field_name: str,
) -> None:
    """Validate a body and one of its default or custom geometry facets."""
    if body_name not in bodies:
        raise ValueError(
            f"{field_name} body {body_name!r} is not declared."
        )

    geometry_definition = bodies[body_name].geometry
    geometry = create_geometry(geometry_definition)
    available_facets = set(geometry.facet_names)
    available_facets.update(geometry_definition.regions)

    if region_name not in available_facets:
        available = ", ".join(sorted(available_facets))
        raise ValueError(
            f"{field_name} region {region_name!r} is not declared "
            f"on body {body_name!r}. Available facets: {available}"
        )


def _validate_boundary_references(
    bodies: dict[str, BodyDefinition],
    boundary_conditions: tuple[BoundaryConditionDefinition, ...],
    constraints: RigidBodyConstraintDefinition,
    loading: LoadingDefinition,
    contact: ContactDefinition | None,
) -> None:
    """Validate body/region references and contact drivers."""
    for index, condition in enumerate(boundary_conditions):
        label = f"boundary_conditions[{index}]"

        if condition.body not in bodies:
            raise ValueError(
                f"{label} body {condition.body!r} is not declared."
            )

        if condition.region is not None:
            _validate_body_region_reference(
                condition.body,
                condition.region,
                bodies,
                label,
            )

    if constraints.reference_body is not None:
        _validate_body_region_reference(
            constraints.reference_body,
            constraints.reference_region,
            bodies,
            "constraints",
        )

    if loading.body is not None:
        _validate_body_region_reference(
            loading.body,
            loading.region,
            bodies,
            "loading",
        )

    if loading.driver is not None:
        if loading.driver not in bodies:
            raise ValueError(
                f"loading.driver body {loading.driver!r} is not declared."
            )

        if bodies[loading.driver].type != "rigid":
            raise ValueError(
                f"loading.driver {loading.driver!r} must reference "
                "a rigid body."
            )



def _build_solver(data: dict[str, Any] | None) -> SolverDefinition:
    """Construct and validate solver settings from YAML."""
    if data is None:
        return SolverDefinition()

    if not isinstance(data, dict):
        raise ValueError("solver must be a YAML mapping.")

    nonlinear_data = data.get("nonlinear", {})

    if not isinstance(nonlinear_data, dict):
        raise ValueError("solver.nonlinear must be a YAML mapping.")

    method = nonlinear_data.get("method", "newton")
    if method != "newton":
        raise ValueError(
            f"Unsupported nonlinear solver method {method!r}. "
            "Currently supported: 'newton'."
        )

    line_search = nonlinear_data.get("line_search", "none")
    if line_search != "none":
        raise ValueError(
            f"Unsupported nonlinear line search {line_search!r}. "
            "Currently supported: 'none'."
        )

    maximum_iterations = nonlinear_data.get("maximum_iterations", 25)
    if (
        isinstance(maximum_iterations, bool)
        or not isinstance(maximum_iterations, int)
        or maximum_iterations < 1
    ):
        raise ValueError(
            "solver.nonlinear.maximum_iterations "
            "must be a positive integer."
        )

    check_deformation = nonlinear_data.get("check_deformation", False)
    if not isinstance(check_deformation, bool):
        raise ValueError(
            "solver.nonlinear.check_deformation must be a boolean."
        )

    quadrature_degree = nonlinear_data.get("deformation_quadrature_degree", 4)
    if (
        isinstance(quadrature_degree, bool)
        or not isinstance(quadrature_degree, int)
        or quadrature_degree < 1
    ):
        raise ValueError(
            "solver.nonlinear.deformation_quadrature_degree "
            "must be a positive integer."
        )

    load_factor_increment = nonlinear_data.get(
        "load_factor_increment",
        0.1,
    )
    if (
        isinstance(load_factor_increment, bool)
        or not isinstance(load_factor_increment, (int, float))
        or not isfinite(load_factor_increment)
        or not 0.0 < load_factor_increment <= 1.0
    ):
        raise ValueError(
            "solver.nonlinear.load_factor_increment "
            "must be a finite number in the interval (0, 1]."
        )

    tolerances = {}
    for name, default in (
        ("relative_tolerance", 1.0e-8),
        ("absolute_tolerance", 1.0e-10),
    ):
        value = nonlinear_data.get(name, default)

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"solver.nonlinear.{name} "
                "must be a finite nonnegative number."
            )

        value = float(value)
        if not isfinite(value) or value < 0.0:
            raise ValueError(
                f"solver.nonlinear.{name} "
                "must be a finite nonnegative number."
            )

        tolerances[name] = value

    return SolverDefinition(
        nonlinear=NonlinearSolverDefinition(
            method=method,
            maximum_iterations=maximum_iterations,
            line_search=line_search,
            check_deformation=check_deformation,
            deformation_quadrature_degree=quadrature_degree,
            load_factor_increment=float(load_factor_increment),
            **tolerances,
        )
    )


def _build_constraints(
    data: dict[str, Any] | None,
) -> RigidBodyConstraintDefinition:
    """Construct the configured rigid-body constraint definition."""
    if data is None:
        return RigidBodyConstraintDefinition()

    if not isinstance(data, dict):
        raise ValueError("constraints must be a YAML mapping.")

    reference_body = data.get("reference_body")
    reference_region = data.get("reference_region")

    if reference_body is not None and not isinstance(reference_body, str):
        raise ValueError("constraints.reference_body must be a string.")

    if reference_region is not None and not isinstance(reference_region, str):
        raise ValueError("constraints.reference_region must be a string.")

    if (reference_body is None) != (reference_region is None):
        raise ValueError(
            "constraints.reference_body and reference_region "
            "must both be specified or both be omitted."
        )

    rigid_body_data = data.get("rigid_body", {})
    if not isinstance(rigid_body_data, dict):
        raise ValueError("constraints.rigid_body must be a YAML mapping.")

    translation_data = rigid_body_data.get("translation", {})
    rotation_data = rigid_body_data.get("rotation", {})

    if not isinstance(translation_data, dict):
        raise ValueError(
            "constraints.rigid_body.translation must be a YAML mapping."
        )

    if not isinstance(rotation_data, dict):
        raise ValueError(
            "constraints.rigid_body.rotation must be a YAML mapping."
        )

    return RigidBodyConstraintDefinition(
        reference_body=reference_body,
        reference_region=reference_region,
        translation_x=_parse_constraint_mode(
            translation_data.get(
                "x", RigidBodyConstraintMode.UNCONSTRAINED.value
            ),
            "constraints.rigid_body.translation.x",
        ),
        translation_y=_parse_constraint_mode(
            translation_data.get(
                "y", RigidBodyConstraintMode.UNCONSTRAINED.value
            ),
            "constraints.rigid_body.translation.y",
        ),
        translation_z=_parse_constraint_mode(
            translation_data.get(
                "z", RigidBodyConstraintMode.UNCONSTRAINED.value
            ),
            "constraints.rigid_body.translation.z",
        ),
        rotation_x=_parse_constraint_mode(
            rotation_data.get(
                "x", RigidBodyConstraintMode.UNCONSTRAINED.value
            ),
            "constraints.rigid_body.rotation.x",
        ),
        rotation_y=_parse_constraint_mode(
            rotation_data.get(
                "y", RigidBodyConstraintMode.UNCONSTRAINED.value
            ),
            "constraints.rigid_body.rotation.y",
        ),
        rotation_z=_parse_constraint_mode(
            rotation_data.get(
                "z", RigidBodyConstraintMode.UNCONSTRAINED.value
            ),
            "constraints.rigid_body.rotation.z",
        ),
    )



def _parse_constraint_mode(
    value: Any,
    field_name: str,
) -> RigidBodyConstraintMode:
    """Parse a rigid-body constraint mode.

    Parameters
    ----------
    value
        YAML value containing the constraint mode.
    field_name
        Configuration field name used in validation messages.

    Returns
    -------
    RigidBodyConstraintMode
        Parsed constraint mode.

    Raises
    ------
    ValueError
        If the value is not a supported constraint mode.
    """
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be a string."
        )

    try:
        return RigidBodyConstraintMode(value)
    except ValueError as exc:
        allowed = tuple(
            mode.value for mode in RigidBodyConstraintMode
        )

        raise ValueError(
            f"Unsupported rigid-body constraint mode {value!r} "
            f"for {field_name}. Expected one of {allowed}."
        ) from exc


def _build_contact(
    data: dict[str, Any] | None,
) -> ContactDefinition | None:
    """Construct configured contact interaction pairs."""
    import math
    from numbers import Real

    if data is None:
        return None

    if not isinstance(data, dict):
        raise ValueError("contact must be a YAML mapping.")

    if "pairs" not in data:
        raise ValueError("Missing required contact field: 'pairs'.")

    pairs_data = data["pairs"]
    if not isinstance(pairs_data, list):
        raise ValueError("contact.pairs must be a YAML list.")

    supported_laws = {"frictionless", "rough"}
    pairs = []

    for index, pair_data in enumerate(pairs_data):
        pair_label = f"contact.pairs[{index}]"

        if not isinstance(pair_data, dict):
            raise ValueError(f"{pair_label} must be a YAML mapping.")

        pair_name = pair_data.get("name")
        if pair_name is not None and (
            not isinstance(pair_name, str) or not pair_name.strip()
        ):
            raise ValueError(
                f"{pair_label}.name must be a non-empty string when provided."
            )

        participants = pair_data.get("participants")
        if not isinstance(participants, list) or len(participants) != 2:
            raise ValueError(
                f"{pair_label}.participants must contain exactly two names."
            )

        if any(
            not isinstance(name, str) or not name.strip()
            for name in participants
        ):
            raise ValueError(
                f"{pair_label}.participants entries must be non-empty strings."
            )

        if participants[0] == participants[1]:
            raise ValueError(
                f"{pair_label}.participants must identify two distinct entities."
            )

        law_data = pair_data.get("law")
        if not isinstance(law_data, dict):
            raise ValueError(f"{pair_label}.law must be a YAML mapping.")

        law_type = law_data.get("type")
        if not isinstance(law_type, str):
            raise ValueError(f"{pair_label}.law.type must be a string.")

        if law_type not in supported_laws:
            raise ValueError(
                f"Unsupported contact law {law_type!r} in {pair_label}. "
                f"Expected one of {tuple(sorted(supported_laws))}."
            )

        normalized_law = dict(law_data)

        if law_type == "frictionless":
            penalty_stiffness = law_data.get("penalty_stiffness")

            if (
                isinstance(penalty_stiffness, bool)
                or not isinstance(penalty_stiffness, Real)
                or not math.isfinite(penalty_stiffness)
                or penalty_stiffness <= 0.0
            ):
                raise ValueError(
                    f"{pair_label}.law.penalty_stiffness must be "
                    "a positive finite number."
                )

            normalized_law["penalty_stiffness"] = float(penalty_stiffness)

        elif law_type == "rough":
            for stiffness_name in (
                "penalty_stiffness",
                "tangential_penalty_stiffness",
            ):
                stiffness = law_data.get(stiffness_name)

                if (
                    isinstance(stiffness, bool)
                    or not isinstance(stiffness, Real)
                    or not math.isfinite(stiffness)
                    or stiffness <= 0.0
                ):
                    raise ValueError(
                        f"{pair_label}.law.{stiffness_name} must be "
                        "a positive finite number."
                    )

                normalized_law[stiffness_name] = float(stiffness)

        pairs.append(
            ContactPairDefinition(
                participants=tuple(participants),
                law=normalized_law,
                name=pair_name,
            )
        )

    return ContactDefinition(pairs=tuple(pairs))


def _build_boundary_conditions(
    data: Any,
) -> tuple[BoundaryConditionDefinition, ...]:
    """Construct independent body-boundary condition records."""
    if data is None:
        return ()

    if not isinstance(data, list):
        raise ValueError("boundary_conditions must be a YAML list.")

    conditions = []

    for index, condition_data in enumerate(data):
        label = f"boundary_conditions[{index}]"

        if not isinstance(condition_data, dict):
            raise ValueError(f"{label} must be a YAML mapping.")

        try:
            body = condition_data["body"]
            condition_type = condition_data["type"]
        except KeyError as exc:
            raise ValueError(
                f"Missing required field {exc.args[0]!r} in {label}."
            ) from exc

        region = condition_data.get("region")

        for field_name, value in (
            ("body", body),
            ("type", condition_type),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{label}.{field_name} must be a non-empty string."
                )

        if region is not None:
            if not isinstance(region, str) or not region.strip():
                raise ValueError(
                    f"{label}.region must be a non-empty string when specified."
                )

        parameters = condition_data.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError(f"{label}.parameters must be a YAML mapping.")

        parameters = dict(parameters)

        if condition_type == "displacement":
            if not isinstance(parameters.get("component"), str):
                raise ValueError(
                    f"{label}.parameters.component must be a string."
                )

            value = parameters.get("value")
            if value is not None:
                try:
                    parameters["value"] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{label}.parameters.value must be numeric or null."
                    ) from exc

        conditions.append(
            BoundaryConditionDefinition(
                body=body,
                region=region,
                type=condition_type,
                parameters=parameters,
            )
        )

    return tuple(conditions)


def _build_loading(
    data: dict[str, Any],
) -> LoadingDefinition:
    """Construct the configured loading definition."""
    if not isinstance(data, dict):
        raise ValueError("loading must be a YAML mapping.")

    try:
        loading_type = data["type"]
        component = data["component"]
        value = data["value"]
    except KeyError as exc:
        raise ValueError(
            f"Missing required loading field: {exc.args[0]!r}."
        ) from exc

    if not isinstance(loading_type, str) or not loading_type.strip():
        raise ValueError("loading.type must be a non-empty string.")

    if not isinstance(component, str) or not component.strip():
        raise ValueError("loading.component must be a non-empty string.")

    body = data.get("body")
    region = data.get("region")
    driver = data.get("driver")

    if (body is None) != (region is None):
        raise ValueError(
            "loading.body and loading.region must both be specified "
            "or both be omitted."
        )

    has_body_region = body is not None
    has_driver = driver is not None

    if has_body_region == has_driver:
        raise ValueError(
            "Specify exactly one loading target: body and region, "
            "or driver."
        )

    for field_name, target in (
        ("body", body),
        ("region", region),
        ("driver", driver),
    ):
        if target is not None and (
            not isinstance(target, str) or not target.strip()
        ):
            raise ValueError(
                f"loading.{field_name} must be a non-empty string."
            )

    try:
        loading_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("loading.value must be numeric.") from exc

    return LoadingDefinition(
        type=loading_type,
        component=component,
        value=loading_value,
        body=body,
        region=region,
        driver=driver,
    )



def _build_mechanics(data: dict[str, Any]) -> MechanicsDefinition:
    """Construct the problem-level mechanics definition."""
    if not isinstance(data, dict):
        raise ValueError("mechanics must be a YAML mapping.")

    if "balance" not in data:
        raise ValueError("Missing required mechanics section: 'balance'.")

    balance_data = data["balance"]
    if not isinstance(balance_data, dict):
        raise ValueError("mechanics.balance must be a YAML mapping.")

    if not balance_data:
        raise ValueError("mechanics.balance must declare at least one balance law.")

    laws = {}
    for law_name, law_data in balance_data.items():
        if not isinstance(law_name, str) or not law_name.strip():
            raise ValueError("Balance law names must be non-empty strings.")

        if law_data is None:
            law_data = {}

        if isinstance(law_data, str):
            formulation = law_data
            parameters = {}
        elif isinstance(law_data, dict):
            formulation = law_data.get("formulation")
            parameters = law_data.get("parameters", {})

            unknown_keys = set(law_data) - {"formulation", "parameters"}
            if unknown_keys:
                unknown = ", ".join(sorted(unknown_keys))
                raise ValueError(
                    f"Unknown configuration keys for "
                    f"mechanics.balance.{law_name}: {unknown}."
                )
        else:
            raise ValueError(
                f"Configuration for mechanics.balance.{law_name} "
                "must be a string or YAML mapping."
            )

        if not isinstance(parameters, dict):
            raise ValueError(
                f"Parameters for mechanics.balance.{law_name} "
                "must be a YAML mapping."
            )

        laws[law_name] = BalanceLawDefinition(
            formulation=formulation,
            parameters=parameters,
        )

    return MechanicsDefinition(
        balance=BalanceDefinition(laws=laws),
    )

def _single_model(
    data: Any,
    field_name: str,
) -> tuple[str, dict[str, Any]]:
    """Extract the single configured model from a mechanics section.

    Parameters
    ----------
    data
        Parsed YAML mechanics model mapping.
    field_name
        Configuration field name used in validation messages.

    Returns
    -------
    tuple[str, dict[str, Any]]
        Model name and its parameter mapping.

    Raises
    ------
    ValueError
        If the section is not a mapping or does not contain exactly
        one model.
    """
    if not isinstance(data, dict):
        raise ValueError(
            f"{field_name} must be a YAML mapping."
        )

    if len(data) != 1:
        raise ValueError(
            f"{field_name} must contain exactly one configured model."
        )

    model_name, parameters = next(iter(data.items()))

    if parameters is None:
        parameters = {}

    if not isinstance(parameters, dict):
        raise ValueError(
            f"Configuration for {field_name}.{model_name} "
            "must be a YAML mapping."
        )

    return model_name, parameters



def _typed_component_data(
    data: Any,
    field_name: str,
) -> tuple[str, dict[str, Any]]:
    """Parse a component expressed as a type and parameter mapping."""
    if not isinstance(data, dict):
        raise ValueError(f"{field_name} must be a YAML mapping.")

    try:
        component_type = data["type"]
    except KeyError as exc:
        raise ValueError(
            f"Missing required field: {field_name}.type."
        ) from exc

    if not isinstance(component_type, str) or not component_type.strip():
        raise ValueError(f"{field_name}.type must be a non-empty string.")

    parameters = data.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError(f"{field_name}.parameters must be a YAML mapping.")

    return component_type, parameters


def _build_discretization(data: Any) -> DiscretizationDefinition:
    """Construct a body's discretization definition."""
    component_type, parameters = _typed_component_data(
        data,
        "discretization",
    )
    return DiscretizationDefinition(
        type=component_type,
        parameters=parameters,
    )


def _build_material(data: Any) -> MaterialDefinition:
    """Construct a body's material definition."""
    component_type, parameters = _typed_component_data(data, "material")
    return MaterialDefinition(
        type=component_type,
        parameters=parameters,
    )


def _build_motion(data: Any) -> MotionDefinition:
    """Construct a body's motion definition."""
    component_type, parameters = _typed_component_data(data, "motion")
    return MotionDefinition(
        type=component_type,
        parameters=parameters,
    )


def _build_mass_properties(data: Any) -> MassPropertiesDefinition:
    """Construct a body's mass-properties definition."""
    component_type, parameters = _typed_component_data(
        data,
        "mass_properties",
    )
    return MassPropertiesDefinition(
        type=component_type,
        parameters=parameters,
    )


def _build_body(data: Any, body_name: str) -> BodyDefinition:
    """Construct one named body and its component definitions."""
    if not isinstance(data, dict):
        raise ValueError(f"bodies.{body_name} must be a YAML mapping.")

    body_type = data.get("type")
    if not isinstance(body_type, str) or not body_type.strip():
        raise ValueError(
            f"bodies.{body_name}.type must be a non-empty string."
        )
    if "geometry" not in data:
        raise ValueError(
            f"Missing required field: bodies.{body_name}.geometry."
        )

    geometry = _build_geometry(data["geometry"])

    discretization = (
        _build_discretization(data["discretization"])
        if "discretization" in data else None
    )
    material = (
        _build_material(data["material"])
        if "material" in data else None
    )

    kinematics = None
    if "kinematics" in data:
        kinematics_type, kinematics_parameters = _typed_component_data(
            data["kinematics"],
            f"bodies.{body_name}.kinematics",
        )
        kinematics = KinematicsDefinition(
            type=kinematics_type,
            parameters=kinematics_parameters,
        )

    motion = (
        _build_motion(data["motion"])
        if "motion" in data else None
    )
    mass_properties = (
        _build_mass_properties(data["mass_properties"])
        if "mass_properties" in data else None
    )

    return BodyDefinition(
        type=body_type,
        geometry=geometry,
        discretization=discretization,
        material=material,
        kinematics=kinematics,
        motion=motion,
        mass_properties=mass_properties,
    )

def _build_geometry(
    data: dict[str, Any],
) -> GeometryDefinition:
    """Construct the declarative geometry definition."""
    if not isinstance(data, dict):
        raise ValueError("geometry must be a YAML mapping.")

    try:
        geometry_type = data["type"]
        parameters = data["parameters"]
    except KeyError as exc:
        raise ValueError(
            f"Missing required geometry field: {exc.args[0]!r}."
        ) from exc

    if not isinstance(geometry_type, str):
        raise ValueError("geometry.type must be a string.")

    if not isinstance(parameters, dict):
        raise ValueError("geometry.parameters must be a YAML mapping.")

    regions_data = data.get("regions", {})
    if not isinstance(regions_data, dict):
        raise ValueError("geometry.regions must be a YAML mapping.")

    regions = {}
    for region_name, region_data in regions_data.items():
        if not isinstance(region_name, str) or not region_name.strip():
            raise ValueError("Geometry region names must be non-empty strings.")
        if not isinstance(region_data, dict):
            raise ValueError(
                f"geometry.regions.{region_name} must be a YAML mapping."
            )

        try:
            region_type = region_data["type"]
        except KeyError as exc:
            raise ValueError(
                f"Missing required field in geometry.regions.{region_name}: "
                f"{exc.args[0]!r}."
            ) from exc

        if not isinstance(region_type, str):
            raise ValueError(
                f"geometry.regions.{region_name}.type must be a string."
            )

        region_parameters = region_data.get("parameters", {})
        if not isinstance(region_parameters, dict):
            raise ValueError(
                f"geometry.regions.{region_name}.parameters "
                "must be a YAML mapping."
            )

        regions[region_name] = RegionDefinition(
            type=region_type,
            parameters=region_parameters,
        )

    return GeometryDefinition(
        type=geometry_type,
        parameters=parameters,
        regions=regions,
    )
