# Simulation Stages

This package contains the stages supporting the simulation lifecycle orchestrated by `runtime/simulation.py`.

Stages are executed in sequence by `SimulationManager`. Each stage encapsulates a distinct part of the simulation workflow and delegates specialized work to the appropriate components.

## Stage Sequence

The following sequence represents the intended development direction. Stages beyond preflight are subject to refinement as the simulation architecture develops.

| Stage | Module | Responsibility |
|---|---|---|
| 0 | `stage0_preflight.py` | Pre-run validation of the problem definition. |
| 1 | `problem_builder.py` | Build the problem, including bodies, formulations, boundary conditions, loading, contact, constraints, and global problem assembly. |
| 2 | TBD | Select analysis strategy. |
| 3 | TBD | Create nonlinear solver. |
| 4 | TBD | Execute analysis. |
| 5 | TBD | Finalize simulation. |

## Stage Conventions

- **Stage 0 is reserved for preflight checks.** It validates the problem definition before simulation construction begins.
- Subsequent stages follow the intended simulation workflow but may be reorganized as development progresses.
- Stage modules encapsulate lifecycle steps; they should delegate specialized physical and numerical operations rather than absorb their implementation.
- `SimulationManager` remains responsible for orchestration and sequencing, not the implementation of mechanics or numerical solution methods.

## Development Status

The stage sequence documents the intended architecture, not a claim that every stage is implemented.

Implementation may be deliberately incomplete at intermediate development milestones.
