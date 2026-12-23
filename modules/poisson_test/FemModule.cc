// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* FemModule.cc                                                (C) 2022-2026 */
/*                                                                           */
/* PoissonTest solver module of ArcaneFEM.                                       */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "FemModule.h"
#include "ElementMatrix.h"
#include "ElementMatrixHexQuad.h"
// enzo
#include <arcane/core/IParallelMng.h>
#include <arcane/core/IMeshMng.h>
#include <arcane/core/MeshHandle.h>
#include <arcane/core/ICartesianMeshGenerationInfo.h>

/*---------------------------------------------------------------------------*/
/**
 * @brief Initializes the FemModulePoissonTest at the start of the simulation.
 *
 * This method initializes degrees of freedom (DoFs) on nodes.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
startInit()
{
  info() << "[ArcaneFem-Info] Started module startInit()";
  Real elapsedTime = platform::getRealTime();

  auto* mesh_mng = subDomain()->meshMng();

  // 2eme arg pour mesh1 voir chat
  IMesh* coarse_mesh = mesh_mng->findMeshHandle("Mesh0").mesh();
  auto* fine_handle = mesh_mng->findMeshHandle("Mesh1", false);
  IMesh* fine_mesh = fine_handle ? fine_handle->mesh() : nullptr;

  auto* coarse_info = ICartesianMeshGenerationInfo::getReference(coarse_mesh, false);

  ax::Runner cpu_runner(ax::eExecutionPolicy::Sequential);
  m_coarse = std::make_unique<MeshState>(coarse_mesh, traceMng(), cpu_runner);
  m_coarse->dofs_on_nodes.initialize(m_coarse->mesh, 1);
  m_coarse->matrix_format = options()->matrixFormatC();

  if (fine_mesh) {
    auto* fine_info = ICartesianMeshGenerationInfo::getReference(fine_mesh, false);

    auto* gpu_runner = subDomain()->acceleratorMng()->defaultRunner();
    m_fine = std::make_unique<MeshState>(fine_mesh, traceMng(), *gpu_runner);
    m_fine->dofs_on_nodes.initialize(m_fine->mesh, 1);
    m_fine->matrix_format = options()->matrixFormatF();
  }
  
  // m_dof_family = m_fine->dofs_on_nodes.dofFamily();///
  m_assemble_linear_system = options()->assembleLinearSystem();
  m_solve_linear_system = options()->solveLinearSystem();
  // m_cross_validation = options()->hasSolutionComparisonFile();
  m_petsc_flags = options()->petscFlags();
  m_use_initial_guess = options()->useInitialGuess();
  m_nb_repetitions = options()->solveRepetitions();
  
  if (m_use_initial_guess && m_solve_linear_system) {
    _initializeProlongationInfo(*m_coarse, m_fine.get());
      
    auto* pm = m_coarse->mesh->parallelMng();

    const auto& coarse = m_prolongation_info.coarse;
    const auto& fine = m_prolongation_info.fine;

    // Communicate fine mesh partitioning to all CPU ranks
    const Int32 fine_part_x = pm->reduce(
      Parallel::ReduceMax, m_fine ? Int32(fine.part_x) : Int32(0));

    const Int32 fine_part_y = pm->reduce(
      Parallel::ReduceMax, m_fine ? Int32(fine.part_y) : Int32(0));

    _createSubCommunicator(
      coarse.part_x, coarse.part_y,
      fine_part_x, fine_part_y);
      
    if (m_fine) {
      _buildProlongation(*m_fine);
    }
  }

  // m_manufactured_solution_tolerance = options()->manufacturedSolutionTolerance();
  // m_manufactured_solution_name = options()->manufacturedSolution();
  // m_has_manufactured_solution = ManufacturedSolutions::isEnabled(m_manufactured_solution_name);

  // Check if the mesh is a quad or hex mesh by examining the number of nodes in the first cell
  /// We suppose both meshes have the same structure.
  UnstructuredMeshConnectivityView connectivity(m_coarse->mesh); 
  const Int32 nb_node = connectivity.cellNode().nbNode(CellLocalId(0));

  if (m_coarse->mesh->dimension() == 2) {
    m_is_quad4_mesh = (nb_node == 4);
    // m_is_quad8_mesh = (nb_node == 8);
    // m_is_quad9_mesh = (nb_node == 9);
  }
  else if (m_coarse->mesh->dimension() == 3) {
    m_is_hexa8_mesh = (nb_node == 8);
    // m_is_hexa20_mesh = (nb_node == 20);
    // m_is_hexa27_mesh = (nb_node == 27);
  }
  
  info() << "[ArcaneFem-Info] Ended module startInit()";
  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"initialize", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Performs the main computation for the FemModulePoissonTest.
 *
 * This method:
 *   1. Stops the time loop after 1 iteration since the equation is steady state.
 *   2. Resets, configures, and initializes the linear system.
 *   3. Executes the stationary solve.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
compute()
{
  info() << "[ArcaneFem-Info] Started module compute()";
  Real elapsedTime = platform::getRealTime();

  // Stop code after computations
  if (m_global_iteration() > 0)
    subDomain()->timeLoopMng()->stopComputeLoop(true);

  String name = options()->linearSystem.serviceName();
  // At the moment some linear systems does not support using a specific matrix format
  bool is_change_format_supported = (name == "HypreLinearSystem") || (name == "PetscLinearSystem") || (name == "AlephLinearSystem") || (name == "AlinaLinearSystem");

  eLinearSystemMatrixFormat format_f = eLinearSystemMatrixFormat::DoK;
  eLinearSystemMatrixFormat format_c = eLinearSystemMatrixFormat::DoK;
  
  if (m_fine) {
    if (is_change_format_supported && (m_fine->matrix_format == "BSR" || m_fine->matrix_format == "AF-BSR"))
      format_f = eLinearSystemMatrixFormat::Csr;

    info() << "[ArcaneFem-Info] Fine matrix format used " << m_fine->matrix_format;
    m_fine->linear_system.reset();
    m_fine->linear_system.setLinearSystemFactory(options()->linearSystem());
  }
  
  if (is_change_format_supported && (m_coarse->matrix_format == "BSR" || m_coarse->matrix_format == "AF-BSR"))
    format_c = eLinearSystemMatrixFormat::Csr;

  info() << "[ArcaneFem-Info] Coarse matrix format used " << m_coarse->matrix_format;
  m_coarse->linear_system.reset();
  m_coarse->linear_system.setLinearSystemFactory(options()->linearSystem());
  if (is_change_format_supported) {
    if (m_fine)
      m_fine->linear_system.initialize(subDomain(), &m_fine->runner, m_fine->dofs_on_nodes.dofFamily(), "Solver", format_f);
    m_coarse->linear_system.initialize(subDomain(), &m_coarse->runner, m_coarse->dofs_on_nodes.dofFamily(), "Solver", format_c);
  }
  else {
    if (m_fine)
      m_fine->linear_system.initialize(subDomain(), &m_fine->runner, m_fine->dofs_on_nodes.dofFamily(), "Solver");
    m_coarse->linear_system.initialize(subDomain(), &m_coarse->runner, m_coarse->dofs_on_nodes.dofFamily(), "Solver");
  }

  if (m_petsc_flags != NULL) {
    CommandLineArguments args = ArcaneFemFunctions::GeneralFunctions::getPetscFlagsFromCommandline(m_petsc_flags);
    if (m_fine)
      m_fine->linear_system.setSolverCommandLineArguments(args);
    m_coarse->linear_system.setSolverCommandLineArguments(args);
  }

  if (m_coarse->matrix_format == "BSR" || m_coarse->matrix_format == "AF-BSR") {
    bool use_csr_in_linear_system = is_change_format_supported || (name == "HypreLinearSystem");
    if (m_coarse->matrix_format == "BSR")
      m_coarse->bsr_format.initialize(m_coarse->mesh, 1, use_csr_in_linear_system, 0);
    else
      m_coarse->bsr_format.initialize(m_coarse->mesh, 1, use_csr_in_linear_system, 1);
    m_coarse->bsr_format.computeSparsity();
  }

  _doStationarySolve(*m_coarse);

  if (m_use_initial_guess && m_solve_linear_system)
  _gatherCoarseSolution(*m_coarse);

  if (m_fine) {
    if (m_fine->matrix_format == "BSR" || m_fine->matrix_format == "AF-BSR") {
      bool use_csr_in_linear_system = is_change_format_supported || (name == "HypreLinearSystem");
      if (m_fine->matrix_format == "BSR")
        m_fine->bsr_format.initialize(m_fine->mesh, 1, use_csr_in_linear_system, 0);
      else
        m_fine->bsr_format.initialize(m_fine->mesh, 1, use_csr_in_linear_system, 1);
      m_fine->bsr_format.computeSparsity();
    }
    _doStationarySolve(*m_fine);
  }

  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(), "compute", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Performs a stationary solve for the FEM system.
 *
 * This method follows a sequence of steps to solve FEM system:
 *
 *   1. _getMaterialParameters()     Retrieves material parameters via
 *   2. _assembleBilinearOperator()  Assembles the FEM  matrix A
 *   3. _assembleLinearOperator()    Assembles the FEM RHS vector b
 *   4. _solve()                     Solves for solution vector u = A^-1*b
 *   5. _updateVariables()           Updates FEM variables u = x
 *   6. _validateResults()           Regression test
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
_doStationarySolve(MeshState& s)
{
  _getMaterialParameters(s);

  if (m_assemble_linear_system) {
    _assembleBilinearOperator(s);
    _assembleLinearOperator(s);
  }

  if (m_solve_linear_system) {

    for (Int32 i = 0; i < m_nb_repetitions; ++i) {
      
      if (&s == m_fine.get() && m_use_initial_guess) 
        _setInitialGuess(s, *m_coarse);
      else
        s.linear_system.solutionVariable().fill(0.0);

      _solve(s);
    }

    _updateVariables(s);

    if (&s == m_fine.get())
      _writeVtkHdf(s);
  }

  // if(m_cross_validation){
  //   _validateResults(s);
  // }
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Retrieves and sets the material parameters for the simulation.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
_getMaterialParameters(MeshState& s)
{
  info() << "[ArcaneFem-Info] Started module _getMaterialParameters()" << " mesh=" << s.mesh->name();
  Real elapsedTime = platform::getRealTime();

  f = options()->f();

  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"get-material-params", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Assembles the FEM linear operator for the current simulation step.
 *
 * This method constructs the right-hand side (RHS) vector by calling then
 * appropriate assembly function based on the execution context:
 *  - CPU-exclusive execution: Calls _assembleLinearOperatorCpu().
 *  - CPU or GPU execution: Calls _assembleLinearOperatorGpu().
 *
 */
 /*---------------------------------------------------------------------------*/

void FemModulePoissonTest::_assembleLinearOperator(MeshState& s)
{

  // if (m_has_manufactured_solution) {
  //   _applyManufacturedSource();
  //   _applyManufacturedDirichlet();
  //   return;
  // }

  if (options()->linearSystem.serviceName() == "HypreLinearSystem" ||
      options()->linearSystem.serviceName() == "PetscLinearSystem")
    _assembleLinearOperatorGpu(s);
  else
    _assembleLinearOperatorCpu(s);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief FEM linear operator for the current simulation step.
 * GPU compatible with HypreDoFLinearSystem and PetscDoFLinearSystem.
 *
 * This method constructs the linear  system by  assembling the LHS matrix
 * and  RHS vector, applying various boundary conditions and source terms.
 *
 * Steps involved:
 *  1. The RHS vector is initialized to zero before applying any conditions.
 *  2. If source terms are specified, they are applied to the RHS vector.
 *  3. If Neumann BC are specified applied to the RHS.
 *  4. If Dirichlet BC/Point are specified apply to the LHS & RHS.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::_assembleLinearOperatorGpu(MeshState& s)
{
  info() << "[ArcaneFem-Info] Started module _assembleLinearOperatorGpu()" << " mesh=" << s.mesh->name();
  Real elapsedTime = platform::getRealTime();

  auto& rhs_values(s.linear_system.rhsVariable());
  rhs_values.fill(0.0);

  // Because of Dirichlet (Penalty) implementation in Hypre.
  s.linear_system.getForcedInfo().fill(false);

  auto queue = &s.queue;
  auto mesh_ptr = s.mesh;

  if (options()->f.isPresent())
    FemUtils::Gpu::BoundaryConditions::applyConstantSourceToRhs(f, s.dofs_on_nodes, s.node_coord, rhs_values, mesh_ptr, queue);

  BC::IArcaneFemBC* bc = nullptr;
  if (s.mesh->name() == "Mesh0")
    bc = options()->boundaryConditionsC();
  else
    bc = options()->boundaryConditionsF();
  if (bc) {
    for (BC::INeumannBoundaryCondition* bs : bc->neumannBoundaryConditions())
      FemUtils::Gpu::BoundaryConditions::applyNeumannToRhs(bs, s.dofs_on_nodes, s.node_coord, rhs_values, mesh_ptr, queue);

    for (BC::IDirichletBoundaryCondition* bs : bc->dirichletBoundaryConditions())
      FemUtils::Gpu::BoundaryConditions::applyDirichletToLhsAndRhs(bs, s.dofs_on_nodes, s.linear_system, mesh_ptr, queue);

    for (BC::IDirichletPointCondition* bs : bc->dirichletPointConditions())
      FemUtils::Gpu::BoundaryConditions::applyPointDirichletToLhsAndRhs(bs, s.dofs_on_nodes, s.linear_system, mesh_ptr, queue);
  }

  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(), "rhs-vector-assembly-gpu", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief FEM linear operator for the current simulation step.
 *
 * This method constructs the linear  system by  assembling the LHS matrix
 * and  RHS vector, applying various boundary conditions and source terms.
 *
 * Steps involved:
 *  1. The RHS vector is initialized to zero before applying any conditions.
 *  2. If source terms are specified, they are applied to the RHS vector.
 *  3. If Neumann BC are specified applied to the RHS.
 *  4. If Dirichlet BC/Point are specified apply to the LHS & RHS.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::_assembleLinearOperatorCpu(MeshState& s)
{
  info() << "[ArcaneFem-Info] Started module _assembleLinearOperatorCpu()" << " mesh=" << s.mesh->name();
  Real elapsedTime = platform::getRealTime();

  VariableDoFReal& rhs_values(s.linear_system.rhsVariable()); // Temporary variable to keep values for the RHS
  rhs_values.fill(0.0);

  auto node_dof(s.dofs_on_nodes.nodeDoFConnectivityView());

  if (options()->f.isPresent())
    ArcaneFemFunctions::BoundaryConditions::applyConstantSourceToRhs(f, s.mesh, node_dof, s.node_coord, rhs_values);

  BC::IArcaneFemBC* bc = nullptr;
  if (s.mesh->name() == "Mesh0")
    bc = options()->boundaryConditionsC();
  else
    bc = options()->boundaryConditionsF();

  if (bc) {
    for (BC::INeumannBoundaryCondition* bs : bc->neumannBoundaryConditions())
      ArcaneFemFunctions::BoundaryConditions::applyNeumannToRhs(bs, s.mesh, node_dof, s.node_coord, rhs_values);

    for (BC::IDirichletBoundaryCondition* bs : bc->dirichletBoundaryConditions())
      ArcaneFemFunctions::BoundaryConditions::applyDirichletToLhsAndRhs(bs, node_dof, s.linear_system, rhs_values);

    for (BC::IDirichletPointCondition* bs : bc->dirichletPointConditions())
      ArcaneFemFunctions::BoundaryConditions::applyPointDirichletToLhsAndRhs(bs, node_dof, s.linear_system, rhs_values);
  }

  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(), "rhs-vector-assembly", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Calls the right function for LHS assembly given as mesh type.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
_assembleBilinearOperator(MeshState& s)
{
  info() << "[ArcaneFem-Info] Started module _assembleBilinearOperator()";
  Real elapsedTime = platform::getRealTime();

  if (s.matrix_format == "BSR") {
    UnstructuredMeshConnectivityView m_connectivity_view(s.mesh);
    auto cn_cv = m_connectivity_view.cellNode();
    auto queue = &s.queue;
    auto command = makeCommand(queue);
    auto in_node_coord = ax::viewIn(command, s.node_coord);

    if (s.mesh->dimension() == 2){
      // if (m_is_quad8_mesh)
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixQuad8Gpu(cell_lid, cn_cv, in_node_coord); });
      // else if (m_is_quad9_mesh)
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixQuad9Gpu(cell_lid, cn_cv, in_node_coord); });
      // else if(m_is_quad4_mesh)
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixQuad4Gpu(cell_lid, cn_cv, in_node_coord); });
      // else
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixTria3Gpu(cell_lid, cn_cv, in_node_coord); });
      if(m_is_quad4_mesh)
        s.bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixQuad4Gpu(cell_lid, cn_cv, in_node_coord); });
      else
        s.bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixTria3Gpu(cell_lid, cn_cv, in_node_coord); });
    }
    else{
      // if (m_is_hexa27_mesh)
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixHexa27Gpu(cell_lid, cn_cv, in_node_coord); });
      // else if (m_is_hexa20_mesh)
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixHexa20Gpu(cell_lid, cn_cv, in_node_coord); });
      // else if(m_is_hexa8_mesh)
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixHexa8Gpu(cell_lid, cn_cv, in_node_coord); });
      // else
      //   m_bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixTetra4Gpu(cell_lid, cn_cv, in_node_coord); });
      if(m_is_hexa8_mesh)
        s.bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixHexa8Gpu(cell_lid, cn_cv, in_node_coord); });
      else
        s.bsr_format.assembleBilinearAtomic([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid) { return _computeElementMatrixTetra4Gpu(cell_lid, cn_cv, in_node_coord); });
    }
    s.bsr_format.toLinearSystem(s.linear_system);
    // m_bsr_format.dumpMatrix("assembled_matrix.bsr");
  }

  if (s.matrix_format == "AF-BSR") {
    UnstructuredMeshConnectivityView m_connectivity_view(s.mesh);
    auto cn_cv = m_connectivity_view.cellNode();
    auto queue = &s.queue;
    auto command = makeCommand(queue);
    auto in_node_coord = ax::viewIn(command, s.node_coord);

    if (s.mesh->dimension() == 2)
      // if (m_is_quad8_mesh)
      //   m_bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorQuad8Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
      // else if (m_is_quad9_mesh)
      //   m_bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorQuad9Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
      // else if(m_is_quad4_mesh)
      //   m_bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorQuad4Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
      // else
      //   m_bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorTria3Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
      if(m_is_quad4_mesh)
        s.bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorQuad4Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
      else
        s.bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorTria3Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
    // else if (m_is_hexa27_mesh)
    //   m_bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorHexa27Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
    // else if (m_is_hexa20_mesh)
    //   m_bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorHexa20Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
    else if (m_is_hexa8_mesh)
      s.bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorHexa8Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });
    else
      s.bsr_format.assembleBilinearAtomicFree([=] ARCCORE_HOST_DEVICE(CellLocalId cell_lid, Int32 node_lid) { return _computeElementVectorTetra4Gpu(cell_lid, cn_cv, in_node_coord, node_lid); });

    s.bsr_format.toLinearSystem(s.linear_system);
    //m_bsr_format.dumpMatrix("assembled_matrix.af-bsr");
  }

  if (s.matrix_format == "DOK") {
    // if (mesh()->dimension() == 3) {
    //   if (m_is_hexa27_mesh)
    //     _assembleBilinear<27>([this](const Cell& cell) { return _computeElementMatrixHexa27(cell); });
    //   else if (m_is_hexa20_mesh)
    //     _assembleBilinear<20>([this](const Cell& cell) { return _computeElementMatrixHexa20(cell); });
    //   else if (m_is_hexa8_mesh)
    //     _assembleBilinear<8>([this](const Cell& cell) { return _computeElementMatrixHexa8(cell); });
    //   else
    //     _assembleBilinear<4>([this](const Cell& cell) { return _computeElementMatrixTetra4(cell); });
    if (s.mesh->dimension() == 3) {
      if (m_is_hexa8_mesh)
        _assembleBilinear<8>(s, [this, &s](const Cell& cell) { return _computeElementMatrixHexa8(s, cell); });
      else
        _assembleBilinear<4>(s, [this, &s](const Cell& cell) { return _computeElementMatrixTetra4(s, cell); });
    }
    else {
      // if (m_is_quad4_mesh)
      //   _assembleBilinear<4>([this](const Cell& cell) { return _computeElementMatrixQuad4(cell); });
      // else if (m_is_quad9_mesh)
      //   _assembleBilinear<9>([this](const Cell& cell) { return _computeElementMatrixQuad9(cell); });
      // else if (m_is_quad8_mesh)
      //   _assembleBilinear<8>([this](const Cell& cell) { return _computeElementMatrixQuad8(cell); });
      // else
      //   _assembleBilinear<3>([this](const Cell& cell) { return _computeElementMatrixTria3(cell); });
      if (m_is_quad4_mesh)
        _assembleBilinear<4>(s, [this, &s](const Cell& cell) { return _computeElementMatrixQuad4(s, cell); });
      else
        _assembleBilinear<3>(s, [this, &s](const Cell& cell) { return _computeElementMatrixTria3(s, cell); });
    }
  }

  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"lhs-matrix-assembly", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Assembles the bilinear operator matrix for the FEM linear system.
 *
 * The method performs the following steps:
 *   1. For each cell, retrieves the cell-specific constant `lambda`.
 *   2. Computes element matrix using provided `compute_element_matrix` function.
 *   3. Assembles global matrix by adding contributions from each cell's element
 *      matrix to the corresponding entries in the global matrix.
 */
/*---------------------------------------------------------------------------*/

template <int N>
void FemModulePoissonTest::
_assembleBilinear(MeshState& s, const std::function<RealMatrix<N, N>(const Cell&)>& compute_element_matrix)
{
  auto node_dof(s.dofs_on_nodes.nodeDoFConnectivityView());

  ENUMERATE_ (Cell, icell, s.mesh->allCells()) {
    Cell cell = *icell;

    auto K_e = compute_element_matrix(cell); // element matrix based on the provided function
    Int32 n1_index = 0;
    for (Node node1 : cell.nodes()) {
      Int32 n2_index = 0;
      for (Node node2 : cell.nodes()) {
        Real v = K_e(n1_index, n2_index);
        if (node1.isOwn()) {
          s.linear_system.matrixAddValue(node_dof.dofId(node1, 0), node_dof.dofId(node2, 0), v);
        }
        ++n2_index;
      }
      ++n1_index;
    }
  }
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Solves the linear system.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
_solve(MeshState& s)
{
  info() << "[ArcaneFem-Info] Started module _solve()" << s.mesh->name();
  Real elapsedTime = platform::getRealTime();

  s.linear_system.applyLinearSystemTransformationAndSolve();

  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"solve-linear-system", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Update the FEM variables.
 *
 * This method performs the following actions:
 *   1. Fetches values of solution from solved linear system to FEM variables,
 *      i.e., it copies RHS DOF to u.
 *   2. Performs synchronize of FEM variables across subdomains.
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
_updateVariables(MeshState& s)
{
  info() << "[ArcaneFem-Info] Started module _updateVariables()" << " mesh=" << s.mesh->name();
  Real elapsedTime = platform::getRealTime();

  {
    VariableDoFReal& dof_u(s.linear_system.solutionVariable());
    auto node_dof(s.dofs_on_nodes.nodeDoFConnectivityView());
    ENUMERATE_ (Node, inode, s.mesh->ownNodes()) {
      Node node = *inode;
      s.u[node] = dof_u[node_dof.dofId(node, 0)];
    }
  }

  s.u.synchronize();

  

  // if (m_has_manufactured_solution) {
  //   _updateManufacturedExactSolution();
  //   m_u_exact.synchronize();
  //   const Real l2_error = _computeManufacturedL2Error();
  //   info() << "[ArcaneFem-Info] Manufactured solution L2 error = " << l2_error;
  //   if (l2_error > m_manufactured_solution_tolerance)
  //     ARCANE_FATAL("Manufactured solution L2 error '{0}' is greater than tolerance '{1}'", l2_error, m_manufactured_solution_tolerance);
  // }

  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"update-variables", elapsedTime);
}

/*---------------------------------------------------------------------------*/
/**
 * @brief Validates and prints the results of the FEM computation.
 *
 * This method performs the following actions:
 *   1. If number of nodes < 200, prints the computed values for each node.
 *   2. Retrieves the filename for the result file from options.
 *   3. If a filename is provided, checks the computed results against result file.
 *
 * @note The result comparison uses a tolerance of 1.0e-4.
 */
/*---------------------------------------------------------------------------*/

// void FemModulePoissonTest::
// _validateResults(MeshState& s)
// {
//   info() << "[ArcaneFem-Info] Started module _validateResults()" << " mesh=" << s.mesh->name();
//   Real elapsedTime = platform::getRealTime();

//   ENUMERATE_ (Node, inode, s.mesh->allNodes()) {
//     Node node = *inode;
//     info() << "u[" << node.uniqueId() << "] = " << s.u[node];
//   }

//   String filename = options()->solutionComparisonFile();

//   checkNodeResultFile(traceMng(), filename, s.u, 1.0e-4);

//   elapsedTime = platform::getRealTime() - elapsedTime;
//   ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"result-validation", elapsedTime);
// }

/*---------------------------------------------------------------------------*/
/**
 * @brief Initialize new initial guess for fine mesh
 */
/*---------------------------------------------------------------------------*/

void FemModulePoissonTest::
_setInitialGuess(MeshState& fine, MeshState& coarse) 
{
  info() << "[ArcaneFem-Info] Started module _setInitialGuess()";
  Real elapsedTime = platform::getRealTime();
  
  coarse.queue.barrier();
  fine.queue.barrier();
  
  // PROLONGATION DE COARSE VERS FINE
  auto* coarse_mesh_info =
    ICartesianMeshGenerationInfo::getReference(coarse.mesh, false);

  if (!coarse_mesh_info)
    ARCANE_FATAL("Cartesian mesh generation information unavailable");

  // 1. transfert de coarse.linear_system.solutionVariable() sur GPU
  _transferCoarseSolutionToGpu(fine);
  _applyProlongation(coarse, fine);

  info() << "[ArcaneFem-Info] Ended module _setInitialGuess()";
  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"set-initial-guess", elapsedTime);
}


void FemModulePoissonTest::
_applyProlongation(MeshState& coarse, MeshState& fine)
{
  info() << "[ArcaneFem-Info] Started module _applyProlongation()";
  Real elapsedTime = platform::getRealTime();

  coarse.queue.barrier();
  fine.queue.barrier();

  // Copier les paramètres nécessaires pour le noyau GPU.
  const auto& grid = m_prolongation_info.coarse;
  const auto& comm = m_communication;

  // Paramètres locaux au domaine GPU
  const Int64 coarse_nx = comm.local_nx;
  const Int64 coarse_ny = comm.local_ny;
  const Real x_min = comm.x_min_local;
  const Real y_min = comm.y_min_local;

  // Paramètres globaux, communs à tous les GPU
  const Real coarse_dx = grid.dx();
  const Real coarse_dy = grid.dy();

  const Int32 rx = static_cast<Int32>(m_prolongation_info.rx());
  const Int32 ry = static_cast<Int32>(m_prolongation_info.ry());

  auto& solution = fine.linear_system.solutionVariable();
  auto node_dof = fine.dofs_on_nodes.nodeDoFConnectivityView();

  {
    auto command = ax::makeCommand(fine.queue);

    auto coords = ax::viewIn(command, fine.node_coord);
    auto weights = ax::viewIn(command, m_prolongation_weights);
    auto coarse_values = ax::viewIn(command, m_coarse_values_gpu);
    auto fine_solution = ax::viewOut(command, solution);

    command << RUNCOMMAND_ENUMERATE(Node, inode, fine.mesh->ownNodes())
    {
      const NodeLocalId node = inode;
      const Real3 position = coords[node];

      // 1. Retrouver la cellule coarse parent.
      const Int64 coarse_cell_id =
        findFirstCoarseParent(
          position,
          x_min, y_min,
          coarse_dx, coarse_dy,
          coarse_nx, coarse_ny);

      // 2. Retrouver la ligne de la table d'interpolation.
      const Int32 relative_pos =
        getInterpolationRow(
          position,
          coarse_cell_id, coarse_nx,
          x_min, y_min,
          coarse_dx, coarse_dy,
          rx, ry);

      // Indices cartésiens du coin inférieur gauche de la cellule.
      const Int64 i = coarse_cell_id % coarse_nx;
      const Int64 j = coarse_cell_id / coarse_nx;

      // 3. Appliquer la ligne de P aux quatre valeurs coarse.
      const Real interpolated_u =
          weights(relative_pos, 0) * coarse_values(i,     j)
        + weights(relative_pos, 1) * coarse_values(i + 1, j)
        + weights(relative_pos, 2) * coarse_values(i + 1, j + 1)
        + weights(relative_pos, 3) * coarse_values(i,     j + 1);

      fine_solution[node_dof.dofId(node, 0)] = interpolated_u;
    };
  }

  fine.queue.barrier();
  solution.synchronize();

  info() << "[ArcaneFem-Info] Ended module _applyProlongation()";
  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"apply-interpolation", elapsedTime);
}


void FemModulePoissonTest::
_buildProlongation(MeshState& fine)
{
  info() << "[ArcaneFem-Info] Started module _buildProlongation()";
  Real elapsedTime = platform::getRealTime();

  const Int32 rx = m_prolongation_info.rx();
  const Int32 ry = m_prolongation_info.ry();
  const Int32 nb_x = rx + 1;
  const Int32 nb_y = ry + 1;
  const Int32 nb_positions = nb_x * nb_y;

  NumArray<Real, MDDim2> weights_cpu{
    eMemoryRessource::Host
  };
  weights_cpu.resize(nb_positions, 4);

  for (Int32 q = 0; q < nb_y; ++q) {
    const Real beta = static_cast<Real>(q) / static_cast<Real>(ry);
    for (Int32 p = 0; p < nb_x; ++p) {
      const Real alpha = static_cast<Real>(p) / static_cast<Real>(rx);
      const Int32 k = p + nb_x * q;

      // Ordre : bas-gauche, bas-droite, haut-droite, haut-gauche.
      weights_cpu(k, 0) = (1.0 - alpha) * (1.0 - beta);
      weights_cpu(k, 1) = alpha         * (1.0 - beta);
      weights_cpu(k, 2) = alpha         * beta;
      weights_cpu(k, 3) = (1.0 - alpha) * beta;
    }
  }

  // Copie simple car même MPI. Utiliser Irecv et Isend quand multi MPI
  m_prolongation_weights.copy(weights_cpu, &fine.queue);

  // Par la suite, 1 CPU broadcast à tous les GPU ? ou à 1 GPU puis transfert inter-GPU

  // Le tableau CPU temporaire doit rester vivant jusqu'à la fin.
  fine.queue.barrier();

  info() << "[ArcaneFem-Info] Ended module _buildProlongation()";
  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"build-interpolation", elapsedTime);
}


void FemModulePoissonTest::
_transferCoarseSolutionToGpu(MeshState& fine)
{
  info() << "[ArcaneFem-Info] Started module _transferCoarseSolutionToGpu()";
  Real elapsedTime = platform::getRealTime();

  m_coarse_values_gpu.copy(m_coarse_values_cpu, &fine.queue);
  fine.queue.barrier();

  info() << "[ArcaneFem-Info] Ended module _transferCoarseSolutionToGpu()";
  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"transfer-coarse2fine", elapsedTime);
}

void FemModulePoissonTest::
_initializeProlongationInfo(MeshState& coarse, MeshState* fine)
{
  info() << "[ArcaneFem-Info] Started module _initializeProlongationInfo()";
  Real elapsedTime = platform::getRealTime();

  auto readGridInfo = [](IMesh* mesh) -> CartesianGridInfo
  {
    auto* mesh_info =
      ICartesianMeshGenerationInfo::getReference(mesh, false);

    const auto nb_cells = mesh_info->globalNbCells();
    const Real3 origin = mesh_info->globalOrigin();
    const Real3 length = mesh_info->globalLength();

    CartesianGridInfo grid;
    grid.nx = nb_cells[0];
    grid.ny = nb_cells[1];

    grid.x_min = origin.x;
    grid.x_max = origin.x + length.x;
    grid.y_min = origin.y;
    grid.y_max = origin.y + length.y;

    grid.part_x = mesh_info->nbSubDomains()[0];
    grid.part_y = mesh_info->nbSubDomains()[1];

    return grid;
  };

  const CartesianGridInfo c = readGridInfo(coarse.mesh);
  m_prolongation_info.coarse = c;
  
  //verif
  info() << "Coarse : nx=" << c.nx << ", ny=" << c.ny
         << ", dx=" << c.dx() << ", dy=" << c.dy();

  if (fine) {
    const CartesianGridInfo f = readGridInfo(fine->mesh);
    m_prolongation_info.fine = f;
    info() << "Fine : nx=" << f.nx << ", ny=" << f.ny
           << ", dx=" << f.dx() << ", dy=" << f.dy();
  
    info() << "Refinement : rx=" << m_prolongation_info.rx()
           << ", ry=" << m_prolongation_info.ry();
  }

  info() << "[ArcaneFem-Info] Ended module _initializeProlongationInfo()";
  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(),"init-interpolation", elapsedTime);
}


void FemModulePoissonTest::
_gatherCoarseSolution(MeshState& coarse)
{
  info() << "[ArcaneFem-Info] Started module _gatherCoarseSolution()";
  Real elapsedTime = platform::getRealTime();

  auto& comm = m_communication;
  const auto& grid = m_prolongation_info.coarse;

  const Int32 rank = coarse.mesh->parallelMng()->commRank();
  const Int32 nb_gpu = comm.masters.size();

  const Int64 nx = grid.nx;
  // const Int64 ny = grid.ny;

  const Real x_min = grid.x_min;
  const Real y_min = grid.y_min;

  const Real dx = grid.dx();
  const Real dy = grid.dy();

  // 1. Prepare local coarse solution
  UniqueArray<Int64> local_ids;
  UniqueArray<Real> local_values;

  auto* mesh_info =
    ICartesianMeshGenerationInfo::getReference(coarse.mesh, false);

  const auto offsets = mesh_info->ownCellOffsets();
  const auto counts = mesh_info->ownNbCells();

  local_ids.reserve(coarse.mesh->ownNodes().size());
  local_values.reserve(coarse.mesh->ownNodes().size());

  ENUMERATE_(Node, inode, coarse.mesh->ownNodes()) {
    Node node = *inode;

    const Real3 position = coarse.node_coord[node];

    const Int64 i = static_cast<Int64>(
      std::llround((position.x - x_min) / dx));
    const Int64 j = static_cast<Int64>(
      std::llround((position.y - y_min) / dy));

    const Int64 global_id = i + j * (nx + 1);

    local_ids.add(global_id);
    local_values.add(coarse.u[node]);
  }

  // Empty contribution for a Master that is not a Worker
  UniqueArray<Int64> empty_ids;
  UniqueArray<Real> empty_values;

  // 2. Iterate over GPU sub-communicators
  for (Int32 gpu = 0; gpu < nb_gpu; ++gpu) {

    auto* pm = comm.communicators[gpu].get();

    // Skip groups to which this rank does not belong
    if (!pm)
      continue;

    const bool is_master = (rank == comm.masters[gpu]);

    const bool is_worker =
      std::find(comm.workers[gpu].begin(),
                comm.workers[gpu].end(),
                rank) != comm.workers[gpu].end();

    // Retrieve the Master's local rank
    const Int32 root = pm->reduce(
      Parallel::ReduceMax,
      is_master ? pm->commRank() : Int32(-1));
    /// Here I should consider that rank 0 is the master

    if (root < 0)
      ARCANE_FATAL("Missing Master for GPU {0}", gpu);

    UniqueArray<Int64> gathered_ids;
    UniqueArray<Real> gathered_values;

    // 3. Gather the coarse solution
    pm->gatherVariable(
      is_worker ? local_ids.constView() : empty_ids.constView(),
      gathered_ids, root);

    pm->gatherVariable(
      is_worker ? local_values.constView() : empty_values.constView(),
      gathered_values, root);

    // 4. Only the Master reconstructs the solution
    if (!is_master)
      continue;

    // 5. Find the bounds of the gathered domain
    Int64 i_min = grid.nx;
    Int64 j_min = grid.ny;
    Int64 i_max = 0;
    Int64 j_max = 0;

    for (Int64 global_id : gathered_ids) {

      const Int64 i = global_id % (nx + 1);
      const Int64 j = global_id / (nx + 1);

      i_min = std::min(i_min, i);
      j_min = std::min(j_min, j);
      i_max = std::max(i_max, i);
      j_max = std::max(j_max, j);
    }

    
    // 6. Store local offsets and dimensions
    comm.local_nx = i_max - i_min;
    comm.local_ny = j_max - j_min;
    comm.x_min_local = x_min + i_min * dx;
    comm.y_min_local = y_min + j_min * dy;

    m_coarse_values_cpu.resize(
      comm.local_nx + 1,
      comm.local_ny + 1);

    // 7. Reconstruct the local coarse solution
    for (Int64 k = 0; k < gathered_ids.size(); ++k) {

      const Int64 global_id = gathered_ids[k];

      const Int64 i = global_id % (nx + 1);
      const Int64 j = global_id / (nx + 1);

      m_coarse_values_cpu(i - i_min, j - j_min)
        = gathered_values[k];
    }
  }

  info() << "[ArcaneFem-Info] Ended module _gatherCoarseSolution()";
  elapsedTime = platform::getRealTime() - elapsedTime;
  ArcaneFemFunctions::GeneralFunctions::printArcaneFemTime(traceMng(), "gather-coarse", elapsedTime);
}

void FemModulePoissonTest::
_createSubCommunicator(Int32 coarse_part_x, Int32 coarse_part_y,
                       Int32 fine_part_x, Int32 fine_part_y)
{
  auto* pm = m_coarse->mesh->parallelMng();

  const Int32 size = pm->commSize();

  const Int32 rx = coarse_part_x / fine_part_x;
  const Int32 ry = coarse_part_y / fine_part_y;

  const Int32 nb_cpu = coarse_part_x * coarse_part_y;
  const Int32 nb_gpu = fine_part_x * fine_part_y;
  const Int32 subset_ratio = nb_cpu / nb_gpu;

  auto getGpuId = [&](Int32 r) {
    const Int32 ic = r % coarse_part_x;
    const Int32 jc = r / coarse_part_x;

    return (ic / rx) + (jc / ry) * fine_part_x;
  };

  auto& comm = m_communication;

  comm.masters.resize(nb_gpu);
  comm.workers.resize(nb_gpu);
  comm.communicators.resize(nb_gpu);

  for (Int32 gpu = 0; gpu < nb_gpu; ++gpu) {

    const Int32 master = gpu * subset_ratio;
    comm.masters[gpu] = master;

    UniqueArray<Int32> members;
    members.add(master);

    for (Int32 r = 0; r < size; ++r) {
      if (getGpuId(r) == gpu) {

        comm.workers[gpu].add(r);

        if (r != master)
          members.add(r);
      }
    }

    comm.communicators[gpu] =
      pm->createSubParallelMngRef(members.constView());
  }
}


////////////////////
void FemModulePoissonTest::_writeVtkHdf(MeshState& fine)
{
  fine.queue.barrier();

  // 1. Create the service (tied to the mesh)
  ServiceBuilder<IPostProcessorWriter> sb(subDomain());
  Ref<IPostProcessorWriter> pp =
    sb.createReference("VtkHdfV2PostProcessor", fine.mesh);

  // 2. Output directory (must already exist)
  pp->setBaseDirectoryName("output/depouillement/fine");
  

  // 3. Time(s) associated with this output
  RealUniqueArray times;
  times.add(m_global_time());
  pp->setTimes(times);

  // 4. Variables to write
  VariableList variables;
  variables.add(fine.u);   // m_abc is your VariableCellReal etc.
  pp->setVariables(variables);

  // 5. Groups to write on (allCells() for the whole mesh)
  ItemGroupList groups;
  groups.add(fine.mesh->allCells());
  pp->setGroups(groups);

  // 6. Trigger the write
  subDomain()->variableMng()->writePostProcessing(pp.get());
}
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ARCANE_REGISTER_MODULE_FEM(FemModulePoissonTest);

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
