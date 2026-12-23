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

#include "Fem_axl.h"

///
#include <cstdio>
#include <memory>
#include <arcane/core/VariableBuildInfo.h>
#include <arcane/accelerator/core/Runner.h>
#include <arcane/accelerator/core/RunQueue.h>
#include <cmath>

///////
#include <arcane/core/IPostProcessorWriter.h>
#include <arcane/core/IVariableMng.h>
#include <arcane/core/ServiceBuilder.h>
#include <arcane/core/VariableCollection.h>
#include <arcane/core/ItemGroup.h>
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


struct CartesianGridInfo
{
  Int64 nx = 0;
  Int64 ny = 0;

  Real x_min = 0.0;
  Real x_max = 0.0;
  Real y_min = 0.0;
  Real y_max = 0.0;

  Int32 part_x =0;
  Int32 part_y =0;
  
  Real dx() const
  {
    return (x_max - x_min) / static_cast<Real>(nx);
  }

  Real dy() const
  {
    return (y_max - y_min) / static_cast<Real>(ny);
  }
};

struct ProlongationInfo
{
  CartesianGridInfo coarse;
  CartesianGridInfo fine;

  Int64 rx() const
  {
    return fine.nx / coarse.nx;
  }

  Int64 ry() const
  {
    return fine.ny / coarse.ny;
  }
};

struct CommunicationInfo
{
  UniqueArray<Int32> masters;
  std::vector<UniqueArray<Int32>> workers;
  std::vector<Ref<IParallelMng>> communicators;
  
  Int64 local_nx = 0;
  Int64 local_ny = 0;

  Real x_min_local = 0.0;
  Real y_min_local = 0.0;
};
///

/*---------------------------------------------------------------------------*/
/**
 * @brief Retrouve le noeud parents dans le maillage Coarse
 *
 * Calcul la position en fonction de x_min, y_min du domaine Omega
 * de dx et dy la dimension des cellules sur le maillage coarse
 * nx et ny, le nombre de cellules dans le maillage coarse
 */
/*---------------------------------------------------------------------------*/
ARCCORE_HOST_DEVICE inline Int64
findFirstCoarseParent(const Real3& position, Real x_min, Real y_min, Real coarse_dx, Real coarse_dy, Real coarse_nx, Real coarse_ny)
{
  Int64 i = static_cast<Int64>(
      ::floor((position.x - x_min) / coarse_dx));

  Int64 j = static_cast<Int64>(
      ::floor((position.y - y_min) / coarse_dy));
  if (i < 0)
    i = 0;
  else if (i >= coarse_nx)
    i = coarse_nx - 1;

  if (j < 0)
    j = 0;
  else if (j >= coarse_ny)
    j = coarse_ny - 1;

  return i + j * static_cast<Int64>(coarse_nx);
}

ARCCORE_HOST_DEVICE inline Int32
getInterpolationRow(const Real3& position, Int64 coarse_cell_id, Int64 coarse_nx, Real x_min, Real y_min, Real coarse_dx, Real coarse_dy, Int32 rx, Int32 ry)
{
  const Int64 i = coarse_cell_id % coarse_nx;
  const Int64 j = coarse_cell_id / coarse_nx;

  const Real x0 = x_min + i * coarse_dx;
  const Real y0 = y_min + j * coarse_dy;

  Int32 p = static_cast<Int32>(
    ::floor((position.x - x0) * rx / coarse_dx + 0.5));
  Int32 q = static_cast<Int32>(
    ::floor((position.y - y0) * ry / coarse_dy + 0.5));

  if (p < 0) p = 0;
  if (p > rx) p = rx;
  if (q < 0) q = 0;
  if (q > ry) q = ry;

  return p + (rx + 1) * q;
}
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
  ///
  void _applyProlongation(MeshState& coarse, MeshState& fine);
  ///

 private:

  ///
  std::unique_ptr<MeshState> m_coarse;
  std::unique_ptr<MeshState> m_fine;

  NumArray<Real, MDDim2> m_coarse_values_gpu{
    eMemoryRessource::Device // unified memory
  };

  NumArray<Real, MDDim2> m_coarse_values_cpu{
    eMemoryRessource::Host
  };

  NumArray<Real, MDDim2> m_prolongation_weights{
    eMemoryRessource::Device // unified memory
  };

  ProlongationInfo m_prolongation_info;
  CommunicationInfo m_communication;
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

  ///
  bool m_use_initial_guess = true;
  Int32 m_nb_repetitions = 1;
  
  void _initializeProlongationInfo(MeshState& coarse, MeshState* fine);
  void _setInitialGuess(MeshState& fine, MeshState& coarse);
  void _buildProlongation(MeshState& fine);
  void _transferCoarseSolutionToGpu(MeshState& fine);     
  void _writeVtkHdf(MeshState& fine);
  void _gatherCoarseSolution(MeshState& coarse);
  void _createSubCommunicator(Int32 coarse_part_x, Int32 coarse_part_y, Int32 fine_part_x, Int32 fine_part_y);
  ///
};

#endif
