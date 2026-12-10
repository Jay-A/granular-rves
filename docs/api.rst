API Reference
=============

The API reference is generated from the Granular RVEs source code.
Python docstrings define the mathematical meaning, configuration,
assumptions, and symbolic behavior of the public mechanics operations.

Problem
-------

.. automodule:: granular_rves.problem.definition
   :members:

.. automodule:: granular_rves.problem.loader
   :members:

Geometry
--------

.. automodule:: granular_rves.problem.geometry.definition
   :members:

.. automodule:: granular_rves.problem.geometry.meshing
   :members:

.. automodule:: granular_rves.problem.geometry.geometry_types.cylinder
   :members:

Mechanics
---------

Mechanics definitions
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: granular_rves.mechanics.definitions
   :members:

.. automodule:: granular_rves.mechanics.rigid_body
   :members:

Kinematics
~~~~~~~~~~

Deformation measures
^^^^^^^^^^^^^^^^^^^^

.. automodule:: granular_rves.mechanics.kinematics.deformation
   :members:

Strain measures
^^^^^^^^^^^^^^^

.. automodule:: granular_rves.mechanics.kinematics.strains
   :members:

Tensor invariants
^^^^^^^^^^^^^^^^^

.. automodule:: granular_rves.mechanics.kinematics.invariants
   :members:

Kinematics model interfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: granular_rves.mechanics.kinematics.finite_strain
   :members:

.. automodule:: granular_rves.mechanics.kinematics.small_strain
   :members:

Stress measures
~~~~~~~~~~~~~~~

.. automodule:: granular_rves.mechanics.stress.measures
   :members:

Elasticity
~~~~~~~~~~

Isotropic elastic parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: granular_rves.mechanics.elasticity.parameters
   :members:

Isotropic constitutive operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: granular_rves.mechanics.elasticity.isotropic
   :members:

Constitutive models
~~~~~~~~~~~~~~~~~~

.. automodule:: granular_rves.mechanics.constitutive.base
   :members:

.. automodule:: granular_rves.mechanics.constitutive.linear_elastic
   :members:

.. automodule:: granular_rves.mechanics.constitutive.neo_hookean
   :members:

Numerical
---------

Boundary conditions
~~~~~~~~~~~~~~~~~~~

.. automodule:: granular_rves.numerical.boundary.dirichlet
   :members:

.. automodule:: granular_rves.numerical.boundary.reference
   :members:

Formulations
~~~~~~~~~~~~

.. automodule:: granular_rves.numerical.formulation.elasticity
   :members:

.. automodule:: granular_rves.numerical.formulation.rigid_body
   :members:

Integration
~~~~~~~~~~~

.. automodule:: granular_rves.numerical.integrator.explicit
   :members:

Solvers
~~~~~~~

.. automodule:: granular_rves.numerical.solver.steady
   :members:

Runtime
-------

.. automodule:: granular_rves.runtime.simulation
   :members:

.. automodule:: granular_rves.runtime.solver
   :members:

Response
--------

.. automodule:: granular_rves.response.reaction
   :members:

I/O
---

.. automodule:: granular_rves.io.output
   :members:
