# Solver Pipeline

## Construction Pipeline

| Step | What it is / does | Primary file(s) | Creates |
|---|---|---|---|
| 1. CLI Entry | Receives command-line arguments and starts execution. | `granular_rves/__main__.py` | Execution context |
| 2. Problem Definition | Parses YAML, constructs declarative definitions, and validates problem-level consistency. | `problem/loader.py`, `problem/definition.py`, `problem/geometry/definition.py`, `common/validation.py` | `ProblemDefinition` and component definitions |
| 3. Build Body Runtimes | Constructs physical bodies and generates independent Lagrangian meshes. | `runtime/body.py`, `meshing/generation.py`, `meshing/factory.py` | Body runtimes; body registry |
| 4. Build Formulations | Establishes body kinematics, constitutive models, and variational formulations using body discretizations and fields. | `mechanics/`, `numerical/formulation/` | Body formulations |
| 5. Resolve Boundary Conditions | Resolves prescribed fields and boundary constraints against body function spaces and regions. | TBD | Resolved boundary conditions |
| 6. Configure Loading | Configures external forces, tractions, and prescribed loading histories. | TBD | Configured loads |
| 7. Build Contact Interactions | Defines interactions and contact enforcement between bodies. | TBD | Contact interactions |
| 8. Build Constraints | Establishes additional kinematic and algebraic constraints. | TBD | Constraints |
| 9. Assemble Global Problem | Combines body and interaction contributions into the global discrete residual and Jacobian system. | TBD | Global problem |
| 10. Nonlinear Solution | Solves the assembled nonlinear system. | TBD | Solution state |
| 11. Output | Writes requested fields and simulation results. | TBD | Output files |

## Stage 1 — Build Problem

**Purpose:** Construct the computational representations of the problem's bodies and progressively assemble the numerical problem.

| Substage | Responsibility | Primary file(s) | Creates |
|---|---|---|---|
| 1.1 Build Body Runtimes | Instantiate body geometry, generate meshes for deformable bodies, and register body identities. | `runtime/body.py`, `meshing/generation.py`, `meshing/factory.py` | `BodyRuntime`, `BodyRegistry`, geometry instances, mesh data |
| 1.2 Build Formulations | Establish body kinematics, constitutive models, and variational formulations using the body's discretization and fields. | `mechanics/`, `numerical/formulation/` | Body formulations |
| 1.3 Resolve Boundary Conditions | Resolve prescribed fields and boundary constraints against body function spaces and regions. | TBD | Resolved boundary conditions |
| 1.4 Configure Loading | Configure external forces, tractions, and prescribed loading histories. | TBD | Configured loads |
| 1.5 Build Contact Interactions | Define contact pairs, detection, and enforcement between bodies. | TBD | Contact interactions |
| 1.6 Build Constraints | Establish additional kinematic and algebraic constraints. | TBD | Constraints |
| 1.7 Assemble Global Problem | Combine body and interaction contributions into the global discrete residual and Jacobian system. | TBD | Global problem |

### Discretization and formulation ownership

- Body-level discretization infrastructure owns finite-element spaces and discrete fields.
- Mechanics formulations declare and consume the fields they require; they do not own function-space construction.
- Formulations define the governing equations, kinematics, constitutive response, and variational contributions.
- Global assembly coordinates fields and degrees of freedom across bodies and interactions.

This separation is intended to support future coupled fields and balance laws, including displacement, temperature, damage, pressure, and dynamic variables.
