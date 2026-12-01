// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* FemModule.h                                                 (C) 2000-2026 */
/*                                                                           */
/* FemModulePoissonTest class definition.                                        */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
#ifndef ARCANEFEM_MODULES_POISSON_H
#define ARCANEFEM_MODULES_POISSON_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include <arcane/utils/CommandLineArguments.h>
#include <arcane/utils/PlatformUtils.h>
#include <arcane/utils/ParameterList.h>
#include <arcane/utils/ApplicationInfo.h>
#include <arcane/utils/ArcaneGlobal.h>
#include <arcane/utils/NumArray.h>

#include <arcane/core/ITimeLoopMng.h>
#include <arcane/core/IItemFamily.h>
#include <arcane/core/ItemGroup.h>
#include <arcane/core/ICaseMng.h>
#include <arcane/core/IMesh.h>
#include <arcane/geometric/GeomElement.h>

#include <arccore/base/NotImplementedException.h>

#include <arcane/accelerator/core/IAcceleratorMng.h>
#include <arcane/accelerator/VariableViews.h>

#include "IDoFLinearSystemFactory.h"
#include "ArcaneFemFunctionsGpu.h"
#include "ArcaneFemFunctions.h"
#include "DoFLinearSystem.h"
#include "FemDoFsOnNodes.h"
#include "IArcaneFemBC.h"
#include "BSRFormat.h"
#include "FemUtils.h"
#include "ManufacturedSolutions.h"

#include "Fem_axl.h"

///
#include <memory>
#include <arcane/core/VariableBuildInfo.h>
#include <arcane/accelerator/core/Runner.h>
#include <arcane/accelerator/core/RunQueue.h>
///

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

using namespace Arcane;
using namespace Arcane::FemUtils;
namespace ax = Arcane::Accelerator;

/*---------------------------------------------------------------------------*/
/**
 * @brief A module for finite element method.
 *
 * This class handles the initialization and computation for finite element
 * method (FEM) simulations, providing methods to  set  up and solve linear
 * systems, assemble FEM operators, and perform result checks.
 */
/*---------------------------------------------------------------------------*/


///
struct MeshState
{
  IMesh* mesh;

  ax::Runner runner;
  ax::RunQueue queue;

  VariableNodeReal u;
  VariableNodeReal u_exact;
  VariableNodeReal3 node_coord;
  String matrix_format="BSR";
  FemDoFsOnNodes dofs_on_nodes;
  BSRFormat bsr_format;
  DoFLinearSystem linear_system;

  MeshState(IMesh* mesh_ptr,
            ITraceMng* trace_mng,
            const ax::Runner& execution_runner)
  : mesh(mesh_ptr)
  , runner(execution_runner)
  , queue(ax::makeQueue(runner))
  , u(VariableBuildInfo(mesh_ptr, "U"))
  , u_exact(VariableBuildInfo(mesh_ptr, "UExact"))
  , node_coord(mesh_ptr->nodesCoordinates())
  , dofs_on_nodes(trace_mng)
  , bsr_format(trace_mng, queue, dofs_on_nodes)
  {}

  MeshState(const MeshState&) = delete;
  MeshState(MeshState&&) = delete;
  MeshState& operator=(MeshState&&) = delete;
  MeshState& operator=(const MeshState&) = delete;
};

struct CoarseMeshGpu
{
  NumArray<Real3, MDDim1> coordinates{eMemoryRessource::Device};
  NumArray<Int32, MDDim2> cell_nodes{eMemoryRessource::Device};
};
///


class FemModulePoissonTest
: public ArcaneFemObject
{
 public:

  explicit FemModulePoissonTest(const ModuleBuildInfo& mbi)
  : ArcaneFemObject(mbi)
  {
    ICaseMng* cm = mbi.subDomain()->caseMng();
    cm->setTreatWarningAsError(true);
    cm->setAllowUnkownRootElelement(false);
  }

  void startInit() override; //! Method called at the beginning of the simulation
  void compute() override; //! Method called at each iteration
  VersionInfo versionInfo() const override { return VersionInfo(1, 0, 0); }

  void _assembleBilinearOperator(MeshState& s);
  void _assembleLinearOperatorGpu(MeshState& s);

 private:

  ///
  std::unique_ptr<MeshState> m_fine;
  std::unique_ptr<MeshState> m_coarse;

  CoarseMeshGpu m_coarse_gpu;
  ///

  // BSRFormat m_bsr_format;
  // DoFLinearSystem m_linear_system;
  // IItemFamily* m_dof_family = nullptr;
  // FemDoFsOnNodes m_dofs_on_nodes;

  Real f;
  // Real m_manufactured_solution_tolerance = 1.0e-1;
  // String m_manufactured_solution_name;

  String m_petsc_flags;
  // String m_matrix_format = "DOK";

  bool m_assemble_linear_system = true;
  bool m_solve_linear_system = true;
  // bool m_cross_validation = false;
  // bool m_has_manufactured_solution = false;
  bool m_is_quad4_mesh = false;
  // bool m_is_quad8_mesh = false;
  // bool m_is_quad9_mesh = false;
  bool m_is_hexa8_mesh = false;
  // bool m_is_hexa20_mesh = false;
  // bool m_is_hexa27_mesh = false;


  void _doStationarySolve(MeshState& s);
  void _getMaterialParameters(MeshState& s);
  void _solve(MeshState& s);
  void _assembleLinearOperatorCpu(MeshState& s);
  void _assembleLinearOperator(MeshState& s);
  void _updateVariables(MeshState& s);
  // void _validateResults(MeshState& s);
  // void _updateManufacturedExactSolution();
  // void _applyManufacturedSource();
  // void _applyManufacturedDirichlet();

  // Real _computeManufacturedL2Error();

  RealMatrix<3, 3> _computeElementMatrixTria3(MeshState& s, Cell cell);
  RealMatrix<4, 4> _computeElementMatrixTetra4(MeshState& s, Cell cell);
  RealMatrix<4, 4> _computeElementMatrixQuad4(MeshState& s, Cell cell);
  // RealMatrix<8, 8> _computeElementMatrixQuad8(Cell cell);
  // RealMatrix<9, 9> _computeElementMatrixQuad9(Cell cell);
  RealMatrix<8, 8> _computeElementMatrixHexa8(MeshState& s, Cell cell);
  // RealMatrix<20, 20> _computeElementMatrixHexa20(Cell cell);
  // RealMatrix<27, 27> _computeElementMatrixHexa27(Cell cell);
  template <int N>
  void _assembleBilinear(MeshState& s, const std::function<RealMatrix<N, N>(const Cell&)>& compute_element_matrix);

  void _setInitialGuess(MeshState& fine, MeshState& coarse);
  void _copyCoarseMeshToGpu(MeshState& coarse, ax::RunQueue& gpu_queue);
};

#endif
