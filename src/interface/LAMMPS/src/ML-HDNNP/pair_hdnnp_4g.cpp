/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/ Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   This file initially came from n2p2 (https://github.com/CompPhysVienna/n2p2)
   Copyright (2018) Andreas Singraber (University of Vienna)

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Emir Kocer
                         Andreas Singraber
------------------------------------------------------------------------- */

#include <mpi.h>
#include <iostream>
#include <cmath>
#include <string.h>
#include <stdlib.h>  //exit(0);
#include <algorithm>
#include <vector>
#include "pair_hdnnp_4g.h"
#include "atom.h"
#include "comm.h"
#include "force.h"
#include "kspace.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "memory.h"
#include "error.h"
#include "update.h"
#include "domain.h" //periodicity
#include "fix_hdnnp.h"
#include "kspace_hdnnp.h"
#ifdef N2P2_GPU
#include "GpuChargeEquilibration.h"
#include "GpuEwaldOperator.h"
#include "GpuDevice.h"
#include <exception>
#endif
#include <chrono> //time
#include <thread>

using namespace LAMMPS_NS;
using namespace std::chrono;
using namespace nnp;
using namespace std;

#define SQR(x) ((x)*(x))

/* ---------------------------------------------------------------------- */

PairHDNNP4G::PairHDNNP4G(LAMMPS *lmp) : Pair(lmp),
    kspacehdnnp                    (nullptr),
    fixhdnnp                       (nullptr),
    periodic                       (false  ),
    showew                         (false  ),
    resetew                        (false  ),
    showewsum                      (0      ),
    maxew                          (0      ),
    numExtrapolationWarningsTotal  (0      ),
    numExtrapolationWarningsSummary(0      ),
    cflength                       (0.0    ),
    cfenergy                       (0.0    ),
    cfenergyElec                   (0.0    ),
    maxCutoffRadius                (0.0    ),
    directory                      (nullptr),
    emap                           (nullptr),
    list                           (nullptr),
    elecList                       (nullptr),
    elecCutoff                     (0.0    ),
    E_recip_global                 (0.0    ),
    chi                            (nullptr),
    hardness                       (nullptr),
    sigmaSqrtPi                    (nullptr),
    gammaSqrt2                     (nullptr),
    dEdQ                           (nullptr),
    forceLambda                    (nullptr),
    grad_tol                       (0.0    ),
    min_tol                        (0.0    ),
    step                           (0.0    ),
    maxit                          (0      ),
    minim_init_style               (0      ),
    E_elec                         (0.0    ),
    kcoeff_sum                     (0.0    ),
    type_all                       (nullptr),
    type_loc                       (nullptr),
    dEdLambda_loc                  (nullptr),
    dEdLambda_all                  (nullptr),
    qall_loc                       (nullptr),
    qall                           (nullptr),
    xx                             (nullptr),
    xy                             (nullptr),
    xz                             (nullptr),
    xx_loc                         (nullptr),
    xy_loc                         (nullptr),
    xz_loc                         (nullptr),
    forceLambda_loc                (nullptr),
    forceLambda_all                (nullptr),
    erfc_val                       (nullptr),
    kcos                           (nullptr),
    ksinx                          (nullptr),
    ksiny                          (nullptr),
    ksinz                          (nullptr),
    gpuQeqMode                     (0      ),
    gpuQeq                         (nullptr),
    gpuQeqStep                     (-1     ),
    gpuQeqEvaluation               (-1     ),
    gpuEwaldMode                   (0      ),
    gpuEwald                       (nullptr),
    gpuEwaldStep                   (-1     ),
    elecEvaluation                 (0      ),
    gpuEwaldEvaluation             (-1     ),
    screening_info                 (nullptr)
{

    MPI_Comm_rank(world,&me);
    MPI_Comm_size(world,&nprocs);

    comSize = 1;
    calcd = 1;
    wricdf = 1.0;
    wricde = 1.0;
    maxcdf = 0.0;
    maxcde = 0.0;
    maxcdq = 0.0;
    nmaxCom = 0;
    fMember = nullptr;
    fCom = nullptr;
    qCom = nullptr;
    eCom = nullptr;
    eatomUsed = nullptr;
}

/* ----------------------------------------------------------------------
   check if allocated, since class can be destructed when incomplete
------------------------------------------------------------------------- */

PairHDNNP4G::~PairHDNNP4G()
{
    // The QEq arrays are allocated by fix hdnnp (FixHDNNP::allocate_QEq())
    // but belong to this pair style: LAMMPS deletes the pair style before
    // the fixes, so they are freed here and not in the fix destructor.
    memory->destroy(chi);
    memory->destroy(hardness);
    memory->destroy(sigmaSqrtPi);
    memory->destroy(gammaSqrt2);
    memory->destroy(screening_info);
    memory->destroy(fMember);
    memory->destroy(fCom);
    memory->destroy(qCom);
    memory->destroy(eCom);
    memory->destroy(eatomUsed);
#ifdef N2P2_GPU
  delete gpuQeq;
  for (auto solver : gpuQeqCom) delete solver;
  delete gpuEwald;
#endif
}

void PairHDNNP4G::compute(int eflag, int vflag)
{
  if(eflag || vflag) ev_setup(eflag,vflag);
  else evflag = vflag_fdotr = eflag_global = eflag_atom = 0;

  // Local energy (of member 0 or the committee average for a committee).
  double energy = 0.0;

  if (interface.getNnpType() == InterfaceLammps::NNPType::HDNNP_2G)
  {
      // Set number of local atoms and add element.
      interface.setLocalAtoms(atom->nlocal,atom->type);

      // Set tags of local atoms.
      interface.setLocalTags(atom->tag);

      // Transfer local neighbor list to NNP interface.
      transferNeighborList();

      // Compute symmetry functions, atomic neural networks and add up energy.
      interface.process();

      // Do all stuff related to extrapolation warnings.
      if(showew == true || showewsum > 0 || maxew >= 0) {
          handleExtrapolationWarnings();
      }

      // get short-range forces of local and ghost atoms.
      interface.getForces(atom->f);

      energy = interface.getEnergy();
  }
  else if (interface.getNnpType() == InterfaceLammps::NNPType::HDNNP_4G)
  {
      if (comSize > 1) energy = computeCommittee();
      else
      {
          computeMember(atom->f);
          energy = interface.getEnergy();
      }

      // TODO check
      memory->destroy(erfc_val);
      
      // Do all stuff related to extrapolation warnings.
      if(showew == true || showewsum > 0 || maxew >= 0) {
          handleExtrapolationWarnings();
      }
  }
  // Add energy contribution to total energy.
  if (eflag_global)
     ev_tally(0,0,atom->nlocal,1,energy,0.0,0.0,0.0,0.0,0.0);

  // Add atomic energy if requested (CAUTION: no physical meaning!).
  if (eflag_atom)
    for (int i = 0; i < atom->nlocal; ++i)
      eatom[i] = (comSize > 1) ? eatomUsed[i] : interface.getAtomicEnergy(i);

  // If virial needed calculate via F dot r.
  if (vflag_fdotr) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   energy and forces of the active committee member (or the single HDNNP)
   with the charges in atom->q, forces added to f (local and ghost atoms)
------------------------------------------------------------------------- */

void PairHDNNP4G::computeMember(double **f)
{
  // Transfer charges into n2p2 before running second set of NNs
  transferCharges();

  // Add electrostatic energy contribution to the total energy before conversion TODO:check
  interface.addElectrostaticEnergy(E_elec + (E_recip_global / nprocs));

  // Run second set of NNs for the short range contributions
  interface.process();

  // Get short-range forces of local and ghost atoms.
  interface.getForces(f);

  // Initialize global arrays
  for (int i =0; i < atom->natoms; i++){
      qall[i] = 0.0;
      qall_loc[i] = 0.0;
      dEdLambda_all[i] = 0.0;
      dEdLambda_loc[i] = 0.0;
      forceLambda[i] = 0.0;
      dEdQ[i] = 0.0;
      forceLambda_loc[i] = 0.0;
      forceLambda_all[i] = 0.0;
      xx_loc[i] = 0.0;
      xy_loc[i] = 0.0;
      xz_loc[i] = 0.0;
      xx[i] = 0.0;
      xy[i] = 0.0;
      xz[i] = 0.0;
      type_loc[i] = 0;
      type_all[i] = 0;
  }

  // Create global sparse arrays here
  for (int i = 0; i < atom->nlocal; i++){
      qall_loc[atom->tag[i]-1] = atom->q[i]; // global charge vector on each proc
      xx_loc[atom->tag[i]-1] = atom->x[i][0];
      xy_loc[atom->tag[i]-1] = atom->x[i][1];
      xz_loc[atom->tag[i]-1] = atom->x[i][2];
      type_loc[atom->tag[i]-1] = atom->type[i];
  }

  // Communicate atomic charges and positions
  MPI_Allreduce(qall_loc,qall,atom->natoms,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(type_loc,type_all,atom->natoms,MPI_INT,MPI_SUM,world);
  MPI_Allreduce(xx_loc,xx,atom->natoms,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(xy_loc,xy,atom->natoms,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(xz_loc,xz,atom->natoms,MPI_DOUBLE,MPI_SUM,world);

  //TODO: it did not work when they were in the constructor as they are in FixHDNNP, check
  if (periodic){
      kspacehdnnp = nullptr;
      kspacehdnnp = (KSpaceHDNNP *) force->kspace_match("^hdnnp",0);
  }

  // Calculates and stores k-space terms for speedup
  calculate_kspace_terms();

  // Calculate dEelecdQ and add pEelecpr contribution to the total force vector
  calculateElecDerivatives(dEdQ,f); // TODO: calculate fElec separately ?

  // Read dEdG array from n2p2
  interface.getdEdQ(dEdQ);

  // Calculate lambda vector that is necessary for optimized force calculation
  calculateForceLambda(); // TODO: lambdaElec & f_elec ?

  // Communicate forceLambda
  for (int i = 0; i < atom->nlocal; i++){
      forceLambda_loc[atom->tag[i]-1] = forceLambda[i];
  }
  for (int i = 0; i < atom->natoms; i++){
      forceLambda_all[i] = 0.0;
  }
  MPI_Allreduce(forceLambda_loc,forceLambda_all,atom->natoms,MPI_DOUBLE,MPI_SUM,world);

  // Add electrostatic contributions and calculate final force vector
  calculateElecForce(f);
}

/* ----------------------------------------------------------------------
   committee of 4G-HDNNPs: all members (prediction mode, check steps of the
   validation mode) or member 0 only, see the declaration
------------------------------------------------------------------------- */

double PairHDNNP4G::computeCommittee()
{
  if (fixhdnnp == nullptr)
    error->all(FLERR, "Committees of 4G-HDNNPs need fix hdnnp");
  growCommittee();
  int const nlocal = atom->nlocal;
  int const nall = nlocal + atom->nghost;
  bigint const step = update->ntimestep;
  bool const prediction = (interface.getCommitteeMode()
                           == InterfaceLammps::CommitteeMode::PREDICTION);
  bool const check = calcd > 0 && step % calcd == 0
                     && (maxcdf > 0.0 || maxcde > 0.0 || maxcdq > 0.0);
  int const n = (prediction || check) ? comSize : 1;
  double **f = atom->f;
  double *q = atom->q;

  std::vector<double> energyLocal(comSize, 0.0);
  for (int i = 0; i < nall; i++)
    for (int k = 0; k < 3 * comSize; k++) fCom[i][k] = 0.0;
  if (periodic) kspacehdnnp = (KSpaceHDNNP *) force->kspace_match("^hdnnp", 0);
  bool const batched = n > 1 && periodic && kspacehdnnp != nullptr
                      && kspacehdnnp->ewaldflag;
  // Prediction: all members side by side. Validation: member 0 alone as a
  // single HDNNP (the run stays identical to member 0 alone), the others
  // side by side.
  int const first = prediction ? 0 : 1;
  for (int c = 0; c < (batched ? first : n); c++) {
    if (c > 0) {
      // Own charges (initial guess: those of the previous member).
      interface.setActiveCommitteeMember(c);
      fixhdnnp->calculate_member_charges();
    }
    for (int i = 0; i < nall; i++) fMember[i][0] = fMember[i][1] = fMember[i][2] = 0.0;
    computeMember(fMember);
    energyLocal[c] = interface.getEnergy();
    for (int i = 0; i < nall; i++)
      for (int k = 0; k < 3; k++) fCom[i][3 * c + k] = fMember[i][k];
    for (int i = 0; i < nlocal; i++) {
      qCom[i][c] = q[i];
      eCom[i][c] = interface.getAtomicEnergy(i);
    }
  }
  if (batched) computeMembersBatched(first, n, energyLocal);
  // Member 0 again for the next time step (fix hdnnp).
  if (n > 1) interface.setActiveCommitteeMember(0);

  // Energy, forces, charges used: member 0 or the averages. The averaged
  // charges keep the total charge (each member has it) but are only
  // reported (and the initial guess of the next charge equilibration).
  double energy = energyLocal[0];
  if (prediction) {
    energy = 0.0;
    for (int c = 0; c < comSize; c++) energy += energyLocal[c] / comSize;
    for (int i = 0; i < nall; i++) {
      for (int k = 0; k < 3; k++) {
        double sum = 0.0;
        for (int c = 0; c < comSize; c++) sum += fCom[i][3 * c + k];
        f[i][k] += sum / comSize;
      }
    }
    for (int i = 0; i < nlocal; i++) {
      double sumQ = 0.0;
      double sumE = 0.0;
      for (int c = 0; c < comSize; c++) {
        sumQ += qCom[i][c];
        sumE += eCom[i][c];
      }
      q[i] = sumQ / comSize;
      eatomUsed[i] = sumE / comSize;
    }
  } else {
    for (int i = 0; i < nall; i++)
      for (int k = 0; k < 3; k++) f[i][k] += fCom[i][k];
    for (int i = 0; i < nlocal; i++) {
      q[i] = qCom[i][0];
      eatomUsed[i] = eCom[i][0];
    }
  }

  if (n > 1) handleCommittee(energyLocal.data());

  return energy;
}

/* ----------------------------------------------------------------------
   members first, ..., n - 1 of a committee side by side (Ewald summation),
   see the declaration; with first = 1 member 0 was computed by
   computeMember()
------------------------------------------------------------------------- */

void PairHDNNP4G::computeMembersBatched(int const first, int const n, std::vector<double> &energyLocal)
{
  int const nlocal = atom->nlocal;
  int const nall = nlocal + atom->nghost;
  int const natoms = atom->natoms;
  int const ntypes = atom->ntypes;
  int const m = n - first;
  int const *tag = atom->tag;
  double *q = atom->q;

  typedef std::vector<std::vector<double>> Table;
  Table qLoc(m, std::vector<double>(nlocal, 0.0));
  Table qAll(m, std::vector<double>(natoms, 0.0));
  Table dEdQMember(m, std::vector<double>(nlocal, 0.0));
  Table lambdaLoc(m, std::vector<double>(nlocal, 0.0));
  Table lambdaAll(m, std::vector<double>(natoms, 0.0));
  Table hardnessMember(m, std::vector<double>(ntypes, 0.0));
  // Force rows of each member (columns of fCom) for local and ghost atoms.
  std::vector<std::vector<double *>> rows(m, std::vector<double *>(nall));
  for (int b = 0; b < m; b++)
    for (int i = 0; i < nall; i++) rows[b][i] = &fCom[i][3 * (first + b)];

  // Charges, short-range networks, their forces and dE/dQ of each member
  // (member 0: charges, electrostatic energy and hardness of fix hdnnp,
  // electronegativity networks evaluated).
  for (int b = 0; b < m; b++) {
    int const c = first + b;
    interface.setActiveCommitteeMember(c);
    if (c > 0) fixhdnnp->calculate_member_charges();
    for (int t = 0; t < ntypes; t++) hardnessMember[b][t] = hardness[t];
    for (int i = 0; i < nlocal; i++) {
      qLoc[b][i] = q[i];
      qAll[b][tag[i] - 1] = q[i];
    }
    transferCharges();
    interface.addElectrostaticEnergy(E_elec + (E_recip_global / nprocs));
    interface.process();
    interface.getForces(rows[b].data());
    energyLocal[c] = interface.getEnergy();
    for (int i = 0; i < nlocal; i++) {
      qCom[i][c] = q[i];
      eCom[i][c] = interface.getAtomicEnergy(i);
    }
    interface.getdEdQ(dEdQMember[b].data());
  }

  // Charges of all atoms of all members (one reduction).
  {
    std::vector<double> local(static_cast<size_t>(m) * natoms);
    std::vector<double> global(static_cast<size_t>(m) * natoms);
    for (int b = 0; b < m; b++)
      std::copy(qAll[b].begin(), qAll[b].end(), local.begin() + static_cast<size_t>(b) * natoms);
    MPI_Allreduce(local.data(), global.data(), m * natoms, MPI_DOUBLE, MPI_SUM, world);
    for (int b = 0; b < m; b++)
      std::copy(global.begin() + static_cast<size_t>(b) * natoms,
                global.begin() + static_cast<size_t>(b + 1) * natoms, qAll[b].begin());
  }

  // dE_elec/dQ and the forces of the electrostatic energy at fixed charges.
  calculateElecDerivativesCommittee(m, qLoc, qAll, dEdQMember, rows);

  // Force Lagrange multipliers of each member (its hardness and dE/dQ).
  for (int b = 0; b < m; b++) {
    interface.setActiveCommitteeMember(first + b);
    for (int t = 0; t < ntypes; t++) hardness[t] = hardnessMember[b][t];
    for (int i = 0; i < natoms; i++) forceLambda[i] = 0.0;
    for (int i = 0; i < nlocal; i++) dEdQ[i] = dEdQMember[b][i];
#ifdef N2P2_GPU
    if (gpuEwaldMode > 0) setupEwaldGpu(); // diagonal of this member
#endif
    calculateForceLambda();
    for (int i = 0; i < nlocal; i++) {
      lambdaLoc[b][i] = forceLambda[i];
      lambdaAll[b][tag[i] - 1] = forceLambda[i];
    }
  }
  {
    std::vector<double> local(static_cast<size_t>(m) * natoms);
    std::vector<double> global(static_cast<size_t>(m) * natoms);
    for (int b = 0; b < m; b++)
      std::copy(lambdaAll[b].begin(), lambdaAll[b].end(), local.begin() + static_cast<size_t>(b) * natoms);
    MPI_Allreduce(local.data(), global.data(), m * natoms, MPI_DOUBLE, MPI_SUM, world);
    for (int b = 0; b < m; b++)
      std::copy(global.begin() + static_cast<size_t>(b) * natoms,
                global.begin() + static_cast<size_t>(b + 1) * natoms, lambdaAll[b].begin());
  }

  // lambda dChi/dr: electronegativity networks of each member again (the
  // symmetry functions of this step are reused).
  for (int b = 0; b < m; b++) {
    interface.setActiveCommitteeMember(first + b);
    interface.setElecDone();
    interface.process();
    interface.getForcesChi(lambdaAll[b].data(), rows[b].data());
  }
  // Next pass of the interface: electronegativities (fix hdnnp).
  interface.setElecDone();

  // Remaining electrostatic forces of all members.
  calculateElecForceCommittee(m, qLoc, qAll, lambdaLoc, lambdaAll, rows);
}

/* ----------------------------------------------------------------------
   calculateElecDerivatives() for m members at once (Ewald summation)
------------------------------------------------------------------------- */

void PairHDNNP4G::calculateElecDerivativesCommittee(
    int const m, std::vector<std::vector<double>> const &qLoc,
    std::vector<std::vector<double>> const &qAll,
    std::vector<std::vector<double>> &dEelecdQ,
    std::vector<std::vector<double *>> &fm)
{
  int const nlocal = atom->nlocal;
  int const *tag = atom->tag;
  int const *type = atom->type;
  double **x = atom->x;
  double const eta = 1.0 / kspacehdnnp->g_ewald;
  double const sqrt2eta = sqrt(2.0) * eta;
  int const kcount = kspacehdnnp->kcount;

  if (kcount > 0) {
    // Structure factors of all members: one pass over the tables, one
    // reduction.
    std::vector<double> local(2 * static_cast<size_t>(m) * kcount, 0.0);
    std::vector<double> S(2 * static_cast<size_t>(m) * kcount, 0.0);
    for (int kk = 0; kk < kcount; kk++) {
      double const *rl = kspacehdnnp->sfexp_rl[kk];
      double const *im = kspacehdnnp->sfexp_im[kk];
      for (int b = 0; b < m; b++) {
        double const *qb = qLoc[b].data();
        double sr = 0.0;
        double si = 0.0;
        for (int i = 0; i < nlocal; i++) {
          sr += qb[i] * rl[i];
          si += qb[i] * im[i];
        }
        local[2 * (static_cast<size_t>(b) * kcount + kk)] = sr;
        local[2 * (static_cast<size_t>(b) * kcount + kk) + 1] = si;
      }
    }
    MPI_Allreduce(local.data(), S.data(), 2 * m * kcount, MPI_DOUBLE, MPI_SUM, world);
    for (int kk = 0; kk < kcount; kk++) {
      double const c = 2.0 * kspacehdnnp->kcoeff[kk];
      double const *rl = kspacehdnnp->sfexp_rl[kk];
      double const *im = kspacehdnnp->sfexp_im[kk];
      for (int b = 0; b < m; b++) {
        double const sr = S[2 * (static_cast<size_t>(b) * kcount + kk)];
        double const si = S[2 * (static_cast<size_t>(b) * kcount + kk) + 1];
        double *d = dEelecdQ[b].data();
        for (int i = 0; i < nlocal; i++) d[i] += c * (rl[i] * sr + im[i] * si);
      }
    }
    for (int b = 0; b < m; b++)
      for (int i = 0; i < nlocal; i++)
        dEelecdQ[b][i] -= qLoc[b][i] * (2.0 / (sqrt2eta * sqrt(M_PI)));
  }

  // Real space (terms of the matrix and screening corrections).
  for (int i = 0; i < nlocal; i++) {
    for (int jj = 0; jj < elecList->numneigh[i]; ++jj) {
      int const j = elecList->firstneigh[i][jj] & NEIGHMASK;
      int const tj = tag[j] - 1;
      double const Aij = erfc_val[i][jj];
      for (int b = 0; b < m; b++) dEelecdQ[b][i] += qAll[b][tj] * Aij;
      double const dx = x[i][0] - x[j][0];
      double const dy = x[i][1] - x[j][1];
      double const dz = x[i][2] - x[j][2];
      double const rij2 = SQR(dx) + SQR(dy) + SQR(dz);
      double const rij = sqrt(rij2) * cflength;
      if (rij < screening_info[2]) {
        int const jmap = atom->map(tag[j]);
        double const gams2 = gammaSqrt2[type[i] - 1][type[jmap] - 1];
        double const erfrij = erf(rij / gams2);
        double const fsrij = screening_f(rij);
        double const dfsrij = screening_df(rij);
        double const sij = erfrij * (fsrij - 1) / rij;
        double const tij = (2 / (sqrt(M_PI) * gams2) * exp(-pow(rij / gams2, 2)) * (fsrij - 1)
                            + erfrij * dfsrij - erfrij * (fsrij - 1) / rij) / rij2;
        for (int b = 0; b < m; b++) {
          double const qi = qLoc[b][i];
          double const qj = qAll[b][tj];
          dEelecdQ[b][i] += qj * sij;
          double const g = 0.5 * qi * qj * tij / cfenergyElec;
          fm[b][i][0] -= g * dx;
          fm[b][i][1] -= g * dy;
          fm[b][i][2] -= g * dz;
          fm[b][j][0] += g * dx;
          fm[b][j][1] += g * dy;
          fm[b][j][2] += g * dz;
        }
      }
    }
  }
}

/* ----------------------------------------------------------------------
   calculateElecForce() for m members at once (Ewald summation), without
   the lambda dChi/dr contraction (InterfaceLammps::getForcesChi())
------------------------------------------------------------------------- */

void PairHDNNP4G::calculateElecForceCommittee(
    int const m, std::vector<std::vector<double>> const &qLoc,
    std::vector<std::vector<double>> const &qAll,
    std::vector<std::vector<double>> const &lambdaLoc,
    std::vector<std::vector<double>> const &lambdaAll,
    std::vector<std::vector<double *>> &fm)
{
  int const nlocal = atom->nlocal;
  int const *tag = atom->tag;
  int const *type = atom->type;
  double **x = atom->x;
  double const eta = 1.0 / kspacehdnnp->g_ewald;
  double const sqrt2eta = sqrt(2.0) * eta;
  int const kcount = kspacehdnnp->kcount;

  if (kcount > 0) {
    // Structure factors of charges and multipliers of all members: one
    // pass over the tables, one reduction.
    size_t const ns = 4 * static_cast<size_t>(m) * kcount;
    std::vector<double> local(ns, 0.0);
    std::vector<double> S(ns, 0.0);
    for (int kk = 0; kk < kcount; kk++) {
      double const *rl = kspacehdnnp->sfexp_rl[kk];
      double const *im = kspacehdnnp->sfexp_im[kk];
      for (int b = 0; b < m; b++) {
        double const *qb = qLoc[b].data();
        double const *lb = lambdaLoc[b].data();
        double qr = 0.0, qi = 0.0, lr = 0.0, li = 0.0;
        for (int i = 0; i < nlocal; i++) {
          qr += qb[i] * rl[i];
          qi += qb[i] * im[i];
          lr += lb[i] * rl[i];
          li += lb[i] * im[i];
        }
        size_t const o = 4 * (static_cast<size_t>(b) * kcount + kk);
        local[o] = qr;
        local[o + 1] = qi;
        local[o + 2] = lr;
        local[o + 3] = li;
      }
    }
    MPI_Allreduce(local.data(), S.data(), static_cast<int>(ns), MPI_DOUBLE, MPI_SUM, world);
    double const cfac = cflength / cfenergyElec;
    std::vector<std::vector<double>> fr(m, std::vector<double>(3 * nlocal, 0.0));
    for (int kk = 0; kk < kcount; kk++) {
      double const kx = kspacehdnnp->kxvecs[kk] * kspacehdnnp->unitk[0];
      double const ky = kspacehdnnp->kyvecs[kk] * kspacehdnnp->unitk[1];
      double const kz = kspacehdnnp->kzvecs[kk] * kspacehdnnp->unitk[2];
      double const c = 2.0 * kspacehdnnp->kcoeff[kk] * cfac;
      double const *rl = kspacehdnnp->sfexp_rl[kk];
      double const *im = kspacehdnnp->sfexp_im[kk];
      for (int b = 0; b < m; b++) {
        size_t const o = 4 * (static_cast<size_t>(b) * kcount + kk);
        double const sqr = S[o], sqi = S[o + 1], slr = S[o + 2], sli = S[o + 3];
        double const *qb = qLoc[b].data();
        double const *lb = lambdaLoc[b].data();
        double *f = fr[b].data();
        for (int i = 0; i < nlocal; i++) {
          double const cosTerm = lb[i] * sqr + qb[i] * (slr + sqr);
          double const sinTerm = lb[i] * sqi + qb[i] * (sli + sqi);
          double const forceK = c * (im[i] * cosTerm - rl[i] * sinTerm);
          f[3 * i + 0] += forceK * kx;
          f[3 * i + 1] += forceK * ky;
          f[3 * i + 2] += forceK * kz;
        }
      }
    }
    for (int b = 0; b < m; b++)
      for (int i = 0; i < nlocal; i++)
        for (int k = 0; k < 3; k++) fm[b][i][k] += fr[b][3 * i + k];
  }

  // Real space: dA/dr once per pair for all members.
  for (int i = 0; i < nlocal; i++) {
    for (int jj = 0; jj < elecList->numneigh[i]; ++jj) {
      int const k = elecList->firstneigh[i][jj] & NEIGHMASK;
      int const tk = tag[k] - 1;
      double const dx = x[i][0] - x[k][0];
      double const dy = x[i][1] - x[k][1];
      double const dz = x[i][2] - x[k][2];
      double const rij2 = SQR(dx) + SQR(dy) + SQR(dz);
      double const rij = sqrt(rij2) * cflength;
      if (rij >= elecCutoff * cflength) continue;
      int const jmap = atom->map(tag[k]);
      double const gams2 = gammaSqrt2[type[i] - 1][type[jmap] - 1];
      double const delr = (2.0 / sqrt(M_PI) * (-exp(-pow(rij / sqrt2eta, 2)) / sqrt2eta
                                               + exp(-pow(rij / gams2, 2)) / gams2)
                           - 1.0 / rij * (erfc(rij / sqrt2eta) - erfc(rij / gams2))) / rij2;
      for (int b = 0; b < m; b++) {
        double const qi = qLoc[b][i];
        double const qk = qAll[b][tk];
        double const li = lambdaLoc[b][i];
        double const lk = lambdaAll[b][tk];
        double const g = 0.5 * (li * qk + lk * qi + qk * qi) * delr / cfenergyElec;
        fm[b][i][0] -= g * dx;
        fm[b][i][1] -= g * dy;
        fm[b][i][2] -= g * dz;
        fm[b][k][0] += g * dx;
        fm[b][k][1] += g * dy;
        fm[b][k][2] += g * dz;
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void PairHDNNP4G::handleCommittee(double const *energyLocal)
{
  bigint const step = update->ntimestep;
  int const nlocal = atom->nlocal;
  bool const prediction = (interface.getCommitteeMode()
                           == InterfaceLammps::CommitteeMode::PREDICTION);

  // Forces: contributions to ghost atoms added to their owners first.
  if (maxcdf > 0.0) {
    comm->reverse_comm(this);
    double const maxLocal = interface.setForcesCom(fCom, wricdf, step);
    double maxForceCom = 0.0;
    MPI_Allreduce(&maxLocal, &maxForceCom, 1, MPI_DOUBLE, MPI_MAX, world);
    if (maxForceCom > maxcdf)
      error->all(FLERR, "Force committee disagreement exceeded set threshold (check maxcdf)");
  }

  // Energy disagreement per atom.
  if (maxcde > 0.0) {
    std::vector<double> global(comSize, 0.0);
    MPI_Allreduce(energyLocal, global.data(), comSize, MPI_DOUBLE, MPI_SUM, world);
    double energy = global[0];
    if (prediction) {
      energy = 0.0;
      for (int c = 0; c < comSize; c++) energy += global[c] / comSize;
    }
    double sum = 0.0;
    for (int c = 0; c < comSize; c++) sum += (energy - global[c]) * (energy - global[c]);
    double const disagreement = sqrt(sum / comSize);
    double const perAtom = disagreement / atom->natoms;
    if (comm->me == 0 && perAtom > wricde)
      interface.writeEnergyCommittee(step, energy, disagreement, atom->natoms);
    if (perAtom > maxcde)
      error->all(FLERR, "Energy committee disagreement per atom exceeded set threshold (check maxcde)");
  }

  // Charge disagreement of each atom (charges used: atom->q).
  if (maxcdq > 0.0) {
    double maxLocal = 0.0;
    for (int i = 0; i < nlocal; i++) {
      double sum = 0.0;
      for (int c = 0; c < comSize; c++)
        sum += (atom->q[i] - qCom[i][c]) * (atom->q[i] - qCom[i][c]);
      maxLocal = MAX(maxLocal, sqrt(sum / comSize));
    }
    double maxChargeCom = 0.0;
    MPI_Allreduce(&maxLocal, &maxChargeCom, 1, MPI_DOUBLE, MPI_MAX, world);
    if (maxChargeCom > maxcdq)
      error->all(FLERR, "Charge committee disagreement exceeded set threshold (check maxcdq)");
  }
}

/* ---------------------------------------------------------------------- */

void PairHDNNP4G::growCommittee()
{
  if (atom->nmax <= nmaxCom) return;
  memory->destroy(fMember);
  memory->destroy(fCom);
  memory->destroy(qCom);
  memory->destroy(eCom);
  memory->destroy(eatomUsed);
  nmaxCom = atom->nmax;
  memory->create(fMember, nmaxCom, 3, "pair:fMember");
  memory->create(fCom, nmaxCom, 3 * comSize, "pair:fCom");
  memory->create(qCom, nmaxCom, comSize, "pair:qCom");
  memory->create(eCom, nmaxCom, comSize, "pair:eCom");
  memory->create(eatomUsed, nmaxCom, "pair:eatomUsed");
}

/* ---------------------------------------------------------------------- */

int PairHDNNP4G::pack_reverse_comm(int n, int first, double *buf)
{
  int m = 0;
  int const last = first + n;
  for (int i = first; i < last; ++i)
    for (int k = 0; k < 3 * comSize; ++k) buf[m++] = fCom[i][k];
  return m;
}

/* ---------------------------------------------------------------------- */

void PairHDNNP4G::unpack_reverse_comm(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; ++i) {
    int const j = list[i];
    for (int k = 0; k < 3 * comSize; ++k) fCom[j][k] += buf[m++];
  }
}

/* ----------------------------------------------------------------------
   global settings
------------------------------------------------------------------------- */

void PairHDNNP4G::settings(int narg, char **arg)
{
  int iarg = 0;

  if (narg == 0) error->all(FLERR,"Illegal pair_style command");

  // default settings
  int len = strlen("nnp/") + 1;
  directory = new char[len];
  strcpy(directory,"nnp/");
  showew = true;
  showewsum = 0;
  maxew = 0;
  resetew = false;
  cflength = 1.0;
  cfenergy = 1.0;
  len = strlen("") + 1;
  emap = new char[len];
  strcpy(emap,"");
  numExtrapolationWarningsTotal = 0;
  numExtrapolationWarningsSummary = 0;

  while(iarg < narg) {
    // set NNP directory
    if (strcmp(arg[iarg],"dir") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      delete[] directory;
      len = strlen(arg[iarg+1]) + 2;
      directory = new char[len];
      sprintf(directory, "%s/", arg[iarg+1]);
      iarg += 2;
    // element mapping
    } else if (strcmp(arg[iarg],"emap") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      delete[] emap;
      len = strlen(arg[iarg+1]) + 1;
      emap = new char[len];
      sprintf(emap, "%s", arg[iarg+1]);
      iarg += 2;
    // show extrapolation warnings
    } else if (strcmp(arg[iarg],"showew") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      if (strcmp(arg[iarg+1],"yes") == 0)
        showew = true;
      else if (strcmp(arg[iarg+1],"no") == 0)
        showew = false;
      else
        error->all(FLERR,"Illegal pair_style command");
      iarg += 2;
    // show extrapolation warning summary
    } else if (strcmp(arg[iarg],"showewsum") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      showewsum = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // maximum allowed extrapolation warnings
    } else if (strcmp(arg[iarg],"maxew") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      maxew = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // reset extrapolation warning counter
    } else if (strcmp(arg[iarg],"resetew") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      if (strcmp(arg[iarg+1],"yes") == 0)
        resetew = true;
      else if (strcmp(arg[iarg+1],"no") == 0)
        resetew = false;
      else
        error->all(FLERR,"Illegal pair_style command");
      iarg += 2;
    // length unit conversion factor
    } else if (strcmp(arg[iarg],"cflength") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      cflength = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // energy unit conversion factor
    } else if (strcmp(arg[iarg],"cfenergy") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      cfenergy = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // committee: check the disagreement every calcd steps
    } else if (strcmp(arg[iarg],"calcd") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      calcd = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // committee: write atoms with a larger force disagreement
    } else if (strcmp(arg[iarg],"wricdf") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      wricdf = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // committee: write energies with a larger disagreement per atom
    } else if (strcmp(arg[iarg],"wricde") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      wricde = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // committee: maximum force disagreement
    } else if (strcmp(arg[iarg],"maxcdf") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      maxcdf = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // committee: maximum energy disagreement per atom
    } else if (strcmp(arg[iarg],"maxcde") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      maxcde = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    // committee: maximum charge disagreement
    } else if (strcmp(arg[iarg],"maxcdq") == 0) {
      if (iarg+2 > narg)
        error->all(FLERR,"Illegal pair_style command");
      maxcdq = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else error->all(FLERR,"Illegal pair_style command");
  }
}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

void PairHDNNP4G::coeff(int narg, char **arg)
{
  if (!allocated) allocate();

  if (narg != 3) error->all(FLERR,"Incorrect args for pair coefficients");

  int ilo,ihi,jlo,jhi;

  utils::bounds(FLERR,arg[0],1,atom->ntypes,ilo,ihi,error);
  utils::bounds(FLERR,arg[1],1,atom->ntypes,jlo,jhi,error);

  maxCutoffRadius = utils::numeric(FLERR,arg[2],false,lmp); // this the cutoff specified via pair_coeff in the input

  // TODO: Check how this flag is set.
  int count = 0;
  for(int i=ilo; i<=ihi; i++) {
    for(int j=MAX(jlo,i); j<=jhi; j++) {
      setflag[i][j] = 1;
      count++;
    }
  }

  if (count == 0) error->all(FLERR,"Incorrect args for pair coefficients");
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairHDNNP4G::init_style()
{
  //int irequest = neighbor->request((void *) this);
  //neighbor->requests[irequest]->pair = 1;
  //neighbor->requests[irequest]->half = 0;
  //neighbor->requests[irequest]->full = 1;
  // Return immediately if NNP setup is already completed.
  if (interface.isInitialized()) {
    setElecCutoff();
    requestNeighborList();
    cfenergyElec = cfenergy * interface.getFourPiEpsilon();
    return;
  }

  // Activate screen and logfile output only for rank 0.
  if (comm->me == 0) {
    if (lmp->screen != NULL)
      interface.log.registerCFilePointer(&(lmp->screen));
    if (lmp->logfile != NULL)
      interface.log.registerCFilePointer(&(lmp->logfile));
  }

  ///TODO: add nnpType
  // Initialize interface on all processors.
  interface.initialize(directory,
                       emap,
                       showew,
                       resetew,
                       showewsum,
                       maxew,
                       cflength,
                       cfenergy,
                       maxCutoffRadius,
                       atom->ntypes,
                       comm->me);
  // LAMMPS cutoff radius (given via pair_coeff) should not be smaller than
  // maximum symmetry function cutoff radius.
  if (maxCutoffRadius < interface.getMaxCutoffRadius())
    error->all(FLERR,"Inconsistent cutoff radius");

  // Committee: forces of all members communicated like the forces (reverse
  // communication, see handleCommittee()).
  comSize = interface.getComSize();
  comm_reverse = (comSize > 1) ? 3 * comSize : 0;
  if (comSize > 1 &&
      interface.getNnpType() != InterfaceLammps::NNPType::HDNNP_4G)
    error->all(FLERR,"Use pair_style hdnnp for committees of 2G-HDNNPs");

    if (interface.getNnpType() == InterfaceLammps::NNPType::HDNNP_4G)
    {
        isPeriodic(); // check for periodicity here
    }
    setElecCutoff();
    requestNeighborList();
    // The electrostatics are evaluated with 4 pi epsilon = 1 (see
    // InterfaceLammps::getQEqParams()): the forces get the factor here.
    cfenergyElec = cfenergy * interface.getFourPiEpsilon();
}

/* ----------------------------------------------------------------------
   neighbor list for the symmetry functions: the pair cutoff given via
   pair_coeff, below the force cutoff reported by init_one() when the
   electrostatics need a longer range (that list belongs to fix hdnnp)
------------------------------------------------------------------------- */

void PairHDNNP4G::requestNeighborList()
{
  auto req = neighbor->add_request(this, NeighConst::REQ_FULL);
  if (elecCutoff > maxCutoffRadius) req->set_cutoff(maxCutoffRadius);
}

/* ----------------------------------------------------------------------
   cutoff of the real-space electrostatics (periodic 4G)

   The real-space Ewald kernel of Gaussian charges,
   [erfc(r/(sqrt(2) eta)) - erfc(r/gamma_ij)] / r with
   gamma_ij = sqrt(2 (sigma_i^2 + sigma_j^2)), has two terms. eta is chosen
   so that the first one has decayed to the Ewald accuracy at the symmetry
   function cutoff (KSpaceHDNNP::init()), but the second one decays with the
   Gaussian widths and can reach much further (about 30 A instead of 8 A for
   typical widths). Neglecting it beyond the symmetry function cutoff gives
   wrong charges, energies and forces, so the real-space loops use a
   separate neighbor list up to where both terms are below the accuracy:
   erfc(x) < accuracy for x > sqrt(-ln(accuracy)).
------------------------------------------------------------------------- */

void PairHDNNP4G::setElecCutoff()
{
  elecCutoff = maxCutoffRadius;
  if (!periodic || force->kspace == nullptr) return;
  double const accuracy = force->kspace->accuracy_relative;
  double const gammaMax = 2.0 * interface.getMaxQsigma(); // sqrt(2 (2 s^2))
  double const rGauss = gammaMax * sqrt(-log(accuracy)) / cflength;
  elecCutoff = MAX(maxCutoffRadius, rGauss);
}

/* ----------------------------------------------------------------------
   init neighbor list(TODO: check this)
------------------------------------------------------------------------- */

void PairHDNNP4G::init_list(int /*id*/, NeighList *ptr)
{
    list = ptr;
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairHDNNP4G::init_one(int i, int j)
{
  // Force cutoff: also covers the real-space electrostatics (setElecCutoff()),
  // so that LAMMPS communicates enough ghost atoms for fix hdnnp's list.
  return elecCutoff;
}

/* ----------------------------------------------------------------------
   proc 0 writes to restart file
------------------------------------------------------------------------- */

void PairHDNNP4G::write_restart(FILE *fp)
{
    return;
}

/* ----------------------------------------------------------------------
   proc 0 reads from restart file, bcasts
------------------------------------------------------------------------- */

void PairHDNNP4G::read_restart(FILE *fp)
{
    return;
}

/* ----------------------------------------------------------------------
   proc 0 writes to restart file
------------------------------------------------------------------------- */

void PairHDNNP4G::write_restart_settings(FILE *fp)
{
    return;
}

/* ----------------------------------------------------------------------
   proc 0 reads from restart file, bcasts
------------------------------------------------------------------------- */

void PairHDNNP4G::read_restart_settings(FILE *fp)
{
    return;
}

/* ----------------------------------------------------------------------
   allocate all arrays
------------------------------------------------------------------------- */

void PairHDNNP4G::allocate()
{
  allocated = 1;
  int n = atom->ntypes;
  int natoms = atom->natoms;
  int nlocal = atom->nlocal;



  memory->create(setflag,n+1,n+1,"pair:setflag");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++)
      setflag[i][j] = 0;

  memory->create(cutsq,n+1,n+1,"pair:cutsq");

  // TODO: add an if and initialize only for 4G
  // Allocate and initialize 4G-related arrays
  dEdQ = nullptr;
  forceLambda = nullptr;
  memory->create(dEdQ,natoms+1,"pair:dEdQ");
  memory->create(forceLambda,natoms+1,"pair:forceLambda");
  memory->create(dEdLambda_loc,natoms,"pair_nnp:dEdLambda_loc");
  memory->create(dEdLambda_all,natoms,"pair_nnp:dEdLambda_all");
  memory->create(qall_loc,natoms,"pair_nnp:qall_loc");
  memory->create(qall,natoms,"pair_nnp:qall");
  memory->create(type_loc,natoms,"pair_nnp:type_loc");
  memory->create(type_all,natoms,"pair_nnp:type_all");
  memory->create(xx,natoms,"pair_nnp:xx");
  memory->create(xy,natoms,"pair_nnp:xy");
  memory->create(xz,natoms,"pair_nnp:xz");
  memory->create(xx_loc,natoms,"pair_nnp:xx_loc");
  memory->create(xy_loc,natoms,"pair_nnp:xy_loc");
  memory->create(xz_loc,natoms,"pair_nnp:xz_loc");
  memory->create(forceLambda_loc,natoms,"pair_nnp:forceLambda_loc");
  memory->create(forceLambda_all,natoms,"pair_nnp:forceLambda_all");
  
  /*memory->create(kcos,nlocal,natoms,"pair_nnp:kcos");
  memory->create(ksinx,nlocal,natoms,"pair_nnp:ksinx");
  memory->create(ksiny,nlocal,natoms,"pair_nnp:ksiny");
  memory->create(ksinz,nlocal,natoms,"pair_nnp:ksinz");*/

  for (int i = 0; i < natoms+1; i++)
  {
      forceLambda[i] = 0.0;
      dEdQ[i] = 0.0;
  }

    /*for (int i = 0; i < nlocal; i++)
    {
        for (int j = 0; j < natoms; j++)
        {
            kcos[i][j] = 0.0;
            ksinx[i][j] = 0.0;
            ksiny[i][j] = 0.0;
            ksinz[i][j] = 0.0;
        }
    }*/

}

// Transfers neighbor lists to n2p2
void PairHDNNP4G::transferNeighborList()
{
  // Transfer neighbor list to NNP.
  double rc2 = maxCutoffRadius * maxCutoffRadius;
  for (int ii = 0; ii < list->inum; ++ii) {
    int i = list->ilist[ii];
    for (int jj = 0; jj < list->numneigh[i]; ++jj) {
      int j = list->firstneigh[i][jj];
      j &= NEIGHMASK;
      double dx = atom->x[i][0] - atom->x[j][0];
      double dy = atom->x[i][1] - atom->x[j][1];
      double dz = atom->x[i][2] - atom->x[j][2];
      double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= rc2) {
        interface.addNeighbor(i,j,atom->tag[j],atom->type[j],dx,dy,dz,d2);
      }
    }
  }
}

void PairHDNNP4G::handleExtrapolationWarnings()
{
  // Get number of extrapolation warnings for local atoms.
  // TODO: Is the conversion from std::size_t to long ok?
  long numCurrentEW = (long)interface.getNumExtrapolationWarnings();

  // Update (or set, resetew == true) total warnings counter.
  if (resetew) numExtrapolationWarningsTotal = numCurrentEW;
  else numExtrapolationWarningsTotal += numCurrentEW;

  // Update warnings summary counter.
  if(showewsum > 0) {
    numExtrapolationWarningsSummary += numCurrentEW;
  }

  // If requested write extrapolation warnings.
  // Requires communication of all symmetry functions statistics entries to
  // rank 0.
  if(showew > 0) {
    // First collect an overview of extrapolation warnings per process.
    long* numEWPerProc = NULL;
    if(comm->me == 0) numEWPerProc = new long[comm->nprocs];
    MPI_Gather(&numCurrentEW, 1, MPI_LONG, numEWPerProc, 1, MPI_LONG, 0, world);

    if(comm->me == 0) {
      for(int i=1;i<comm->nprocs;i++) {
        if(numEWPerProc[i] > 0) {
          long bs = 0;
          MPI_Status ms;
          // Get buffer size.
          MPI_Recv(&bs, 1, MPI_LONG, i, 0, world, &ms);
          char* buf = new char[bs];
          // Receive buffer.
          MPI_Recv(buf, bs, MPI_BYTE, i, 0, world, &ms);
          interface.extractEWBuffer(buf, bs);
          delete[] buf;
        }
      }
      interface.writeExtrapolationWarnings();
    }
    else if(numCurrentEW > 0) {
      // Get desired buffer length for all extrapolation warning entries.
      long bs = interface.getEWBufferSize();
      // Allocate and fill buffer.
      char* buf = new char[bs];
      interface.fillEWBuffer(buf, bs);
      // Send buffer size and buffer.
      MPI_Send(&bs, 1, MPI_LONG, 0, 0, world);
      MPI_Send(buf, bs, MPI_BYTE, 0, 0, world);
      delete[] buf;
    }

    if(comm->me == 0) delete[] numEWPerProc;
  }

  // If requested gather number of warnings to display summary.
  if(showewsum > 0 && update->ntimestep % showewsum == 0) {
    long globalEW = 0;
    // Communicate the sum over all processors to proc 0.
    MPI_Reduce(&numExtrapolationWarningsSummary,
               &globalEW, 1, MPI_LONG, MPI_SUM, 0, world);
    // Write to screen or logfile.
    if(comm->me == 0) {
      if(screen) {
        fprintf(screen,
                "### NNP EW SUMMARY ### TS: %10ld EW %10ld EWPERSTEP %10.3e\n",
                update->ntimestep,
                globalEW,
                double(globalEW) / showewsum);
      }
      if(logfile) {
        fprintf(logfile,
                "### NNP EW SUMMARY ### TS: %10ld EW %10ld EWPERSTEP %10.3e\n",
                update->ntimestep,
                globalEW,
                double(globalEW) / showewsum);
      }
    }
    // Reset summary counter.
    numExtrapolationWarningsSummary = 0;
  }

  // Stop if maximum number of extrapolation warnings is exceeded.
  if (numExtrapolationWarningsTotal > maxew) {
    error->one(FLERR,"Too many extrapolation warnings");
  }

  // Reset internal extrapolation warnings counters.
  interface.clearExtrapolationWarnings();
}

// Write atomic charges into n2p2
void PairHDNNP4G::transferCharges()
{
    for (int i = 0; i < atom->nlocal; ++i) {
        interface.addCharge(i,atom->q[i]);
    }
}

// Reciprocal-space terms of lambda used by forceLambda_df: structure factors
// of all reciprocal vectors with one MPI_Allreduce (real and imaginary parts
// interleaved).
void PairHDNNP4G::forceLambda_structureFactors(const gsl_vector *v)
{
    if (!periodic) return;
    int const nlocal = atom->nlocal;
    int const *tag = atom->tag;
    int const kcount = kspacehdnnp->kcount;
    std::vector<double> sf_loc(2 * kcount, 0.0);
    std::vector<double> sf(2 * kcount, 0.0);
    std::vector<double> lambda(nlocal);
    for (int i = 0; i < nlocal; i++) lambda[i] = gsl_vector_get(v,tag[i]-1);
    for (int k = 0; k < kcount; k++) // over k-space
    {
        double const *rl = kspacehdnnp->sfexp_rl[k];
        double const *im = kspacehdnnp->sfexp_im[k];
        for (int i = 0; i < nlocal; i++)
        {
            sf_loc[2 * k] += lambda[i] * rl[i];
            sf_loc[2 * k + 1] += lambda[i] * im[i];
        }
    }
    MPI_Allreduce(sf_loc.data(),sf.data(),2 * kcount,MPI_DOUBLE,MPI_SUM,world);
    for (int k = 0; k < kcount; k++)
    {
        kspacehdnnp->sf_real[k] = sf[2 * k];
        kspacehdnnp->sf_im[k] = sf[2 * k + 1];
    }
}

// forceLambda gradient
void PairHDNNP4G::forceLambda_df(const gsl_vector *v, gsl_vector *dEdLambda)
{
    int i,j,jmap;
    int nlocal = atom->nlocal;
    int nall = atom->natoms;
    int *tag = atom->tag;
    int *type = atom->type;

    double **x = atom->x;
    double val;
    double grad;
    double grad_sum,grad_sum_loc,grad_i;
    double local_sum;

    double eta;

    if (periodic) eta = 1 / kspacehdnnp->g_ewald; // LAMMPS truncation

    grad_sum = 0.0;
    grad_sum_loc = 0.0;
    if (periodic)
    {
        double sqrt2eta = (sqrt(2.0) * eta);
        // Reciprocal space of all local atoms, reciprocal vectors in the outer
        // loop (contiguous rows of the tables, same order of the terms of
        // each atom's sum as one loop per atom).
        std::vector<double> recip(nlocal, 0.0);
        for (int k = 0; k < kspacehdnnp->kcount; k++) // over k-space
        {
            double const c = 2.0 * kspacehdnnp->kcoeff[k];
            double const sr = kspacehdnnp->sf_real[k];
            double const si = kspacehdnnp->sf_im[k];
            double const *rl = kspacehdnnp->sfexp_rl[k];
            double const *im = kspacehdnnp->sfexp_im[k];
            for (i = 0; i < nlocal; i++)
            {
                recip[i] += c * (sr * rl[i] + si * im[i]);
            }
        }
        for (i = 0; i < nlocal; i++) // over local atoms
        {
            double const lambda_i = gsl_vector_get(v,tag[i]-1);

            // Reciprocal space
            double ksum = recip[i];

            // Real space
            double jsum = 0.0;
            for (int jj = 0; jj < elecList->numneigh[i]; ++jj) {
                j = elecList->firstneigh[i][jj];
                j &= NEIGHMASK;
                double const lambda_j = gsl_vector_get(v, tag[j]-1);
                //jmap = atom->map(tag[j]);
                //double const dx = x[i][0] - x[j][0];
                //double const dy = x[i][1] - x[j][1];
                //double const dz = x[i][2] - x[j][2];
                //double const rij = sqrt(SQR(dx) + SQR(dy) + SQR(dz)) * cflength;
                //double erfcRij = (erfc(rij / sqrt2eta) - erfc(rij / gammaSqrt2[type[i]-1][type[jmap]-1]));
                //jsum += lambda_j * erfcRij / rij;
                jsum += lambda_j * erfc_val[i][jj];
            }
            grad = jsum + ksum + dEdQ[i] + hardness[type[i]-1]*lambda_i +
                   lambda_i * (1/(sigmaSqrtPi[type[i]-1])- 2/(eta * sqrt(2.0 * M_PI)));
            grad_sum_loc += grad;
            dEdLambda_loc[tag[i]-1] = grad; // fill gradient array based on tags instead of local IDs
        }
    }else
    {
        // Local atoms i (vectors indexed by tag - 1) and all atoms j of the
        // structure (global positions xx, xy, xz and types type_all, see
        // compute()), as in FixHDNNP::QEq_df().
        for (i = 0; i < nlocal; i++) {
            int const ti = tag[i] - 1;
            double const lambda_i = gsl_vector_get(v, ti);
            local_sum = 0.0;
            for (j = 0; j < nall; j++) {
                if (j != ti) {
                    double const lambda_j = gsl_vector_get(v, j);
                    double const dx = xx[j] - x[i][0];
                    double const dy = xy[j] - x[i][1];
                    double const dz = xz[j] - x[i][2];
                    double const rij = sqrt(SQR(dx) + SQR(dy) + SQR(dz)) * cflength;
                    local_sum += lambda_j * erf(rij / gammaSqrt2[type[i]-1][type_all[j]-1]) / rij;
                }
            }
            val = dEdQ[i] + hardness[type[i]-1]*lambda_i +
                  lambda_i/(sigmaSqrtPi[type[i]-1]) + local_sum;
            grad_sum_loc += val;
            dEdLambda_loc[ti] = val;
        }
    }

    MPI_Allreduce(dEdLambda_loc,dEdLambda_all,atom->natoms,MPI_DOUBLE,MPI_SUM,world);
    MPI_Allreduce(&grad_sum_loc,&grad_sum,1,MPI_DOUBLE,MPI_SUM,world);

    // Gradient projection //TODO: communication ?
    for (i = 0; i < nall; i++){
        grad_i = dEdLambda_all[i];
        gsl_vector_set(dEdLambda,i,grad_i - (grad_sum)/nall);
    }

}

// Calculate forcelambda vector $\lambda_i$ that is required for optimized force calculation
void PairHDNNP4G::calculateForceLambda()
{
#ifdef N2P2_GPU
    {
        // Direct solution on the GPU: A lambda + mu = -dE/dQ, sum lambda = 0,
        // with the factorization of the charge equilibration of this step.
        std::vector<double> rhs(atom->nlocal);
        for (int i = 0; i < atom->nlocal; i++) rhs[i] = -dEdQ[i];
        std::vector<double> lambda(atom->natoms);
        if (solveChargeEquilibrationGpu(rhs.data(), 0.0, lambda.data(), false)) {
            for (int i = 0; i < atom->nlocal; i++) {
                forceLambda[i] = lambda[atom->tag[i] - 1];
            }
            return;
        }
    }
#endif
    int i;
    int nsize;
    int nlocal;

    nsize = atom->natoms; // total number of atoms
    nlocal = atom->nlocal; // total number of atoms

    gsl_vector *x; // charge vector in our case

    for (int i =0; i < atom->natoms; i++) {
        dEdLambda_all[i] = 0.0;
        dEdLambda_loc[i] = 0.0;
        forceLambda_loc[i] = 0.0;
        forceLambda_all[i] = 0.0;
    }

    // Communicate forceLambda
    for (int i = 0; i < atom->nlocal; i++){
        forceLambda_loc[atom->tag[i]-1] = forceLambda[i];
    }
    MPI_Allreduce(forceLambda_loc,forceLambda_all,atom->natoms,MPI_DOUBLE,MPI_SUM,world);


    // TODO : check
    x = gsl_vector_alloc(nsize);
    for (i = 0; i < nsize; i++) {
        gsl_vector_set(x,i,forceLambda_all[i]);
    }

    // Quadratic function of lambda with sum(lambda) = 0: conjugate gradients
    // (see FixHDNNP::calculate_QEqCharges()).
    double lsum = 0.0;
    for (i = 0; i < nsize; i++) lsum += gsl_vector_get(x, i);
    for (i = 0; i < nsize; i++)
    {
        gsl_vector_set(x, i, gsl_vector_get(x, i) - lsum / nsize);
    }
    double norm = 0.0;
#ifdef N2P2_GPU
    // Matrix rows set up by fix hdnnp in this time step.
    if (gpuEwaldMode > 0 && gpuEwaldStep == update->ntimestep) {
        projectedConjugateGradient(
            [this](const gsl_vector *v, gsl_vector *g)
            {
                gradientEwaldGpu(v, dEdQ, dEdLambda_loc, dEdLambda_all, g);
            },
            x, grad_tol, maxit, &norm);
    } else
#endif
    projectedConjugateGradient(
        [this](const gsl_vector *v, gsl_vector *g)
        {
            forceLambda_structureFactors(v);
            forceLambda_df(v, g);
        },
        x, grad_tol, maxit, &norm);

    // Read charges before deallocating x
    for (i = 0; i < nlocal; i++) {
        forceLambda[i] = gsl_vector_get(x,atom->tag[i]-1);
    }

    gsl_vector_free(x);
}

void PairHDNNP4G::calculate_kspace_terms()
{
    int i,j,k;
    int nlocal = atom->nlocal;
    int nall = atom->natoms;

    double **x = atom->x;
    double dx,dy,dz;
    double kdum_cos,kdum_sinx,kdum_siny,kdum_sinz;

    // No reciprocal space (and no KSpaceHDNNP) for non-periodic systems.
    if (!periodic) return;

    // This term is used in dEdQ calculation and can be calculated beforehand
    for (k = 0; k < kspacehdnnp->kcount; k++)
    {
        kcoeff_sum += 2 * kspacehdnnp->kcoeff[k];
    }

    for (i = 0; i < nlocal; i++)
    {
        for (j = 0; j < nall; j++)
        {
            kdum_cos = 0.0;
            kdum_sinx = 0.0;
            kdum_siny = 0.0;
            kdum_sinz = 0.0;

            /*dx = x[i][0] - xx[j];
            dy = x[i][1] - xy[j];
            dz = x[i][2] - xz[j];

            for (int k = 0; k < kspacehdnnp->kcount; k++) {
                double kx = kspacehdnnp->kxvecs[k] * kspacehdnnp->unitk[0];
                double ky = kspacehdnnp->kyvecs[k] * kspacehdnnp->unitk[1];
                double kz = kspacehdnnp->kzvecs[k] * kspacehdnnp->unitk[2];
                double kdr = (dx * kx + dy * ky + dz * kz) * cflength;

                    // Cos term
                    if (dx != 0.0) kdum_cos += 2.0 * kspacehdnnp->kcoeff[k] * cos(kdr);

                    // Sin terms
                    double sinkdr = sin(kdr);
                    kdum_sinx -= 2.0 * kspacehdnnp->kcoeff[k] * sinkdr * kx;
                    kdum_siny -= 2.0 * kspacehdnnp->kcoeff[k] * sinkdr * ky;
                    kdum_sinz -= 2.0 * kspacehdnnp->kcoeff[k] * sinkdr * kz;
            }
            kcos[i][j] = kdum_cos;
            ksinx[i][j] = kdum_sinx;
            ksiny[i][j] = kdum_siny;
            ksinz[i][j] = kdum_sinz;*/
        }
    }
}

// Calculate $dEelec/dQ_i$ and add one part of the $\partial Eelec/\partial Q_i$ contribution to the total force vector
/* ----------------------------------------------------------------------
   direct solution of the charge equilibration system (GPU builds)

   Solves [A 1; 1^T 0] [x; mu] = [b; c] for all atoms with the matrix of the
   charge equilibration (see nnp::GpuChargeEquilibration) on the GPU of
   rank 0, which replaces the iterative minimization of the charges
   (b = -chi, c = total charge) and of the Lagrange multipliers of the forces
   (b = -dE/dQ, c = 0). rhsLocal: b of the local atoms; solutionAll: x of
   all atoms by tag - 1, on all ranks. factorize: build and factorize the
   matrix for the current positions (otherwise the factorization of this
   time step is reused). Returns false if the iterative solvers are used:
   PPPM, triclinic box, more than directMaxAtoms atoms or a matrix exceeding
   the memory budget. The conjugate gradients with the matrix applied on the
   GPUs (setupEwaldGpu()) cost less from a few thousand atoms on: measured
   on A100 (SPC/Fw water, Ewald 1e-3, s/step direct vs iterative), 4 GPUs:
   1260 atoms 0.0147 vs 0.0153, 2520 0.0364 vs 0.0353, 3780 0.0678 vs 0.0601,
   7560 0.306 vs 0.217; 1 GPU: 2520 0.058 vs 0.059, 3780 0.116 vs 0.116,
   7560 0.51 vs 0.48. The direct solution scales with the cube of the number
   of atoms (and its matrix with the square), the iterative one about
   linearly per iteration.
------------------------------------------------------------------------- */

bool PairHDNNP4G::solveChargeEquilibrationGpu(double const* rhsLocal,
                                              double constraint,
                                              double* solutionAll,
                                              bool factorize)
{
#ifdef N2P2_GPU
  // Set in compute(), which may not have run yet (fix hdnnp at setup).
  if (periodic && kspacehdnnp == nullptr) {
    kspacehdnnp = (KSpaceHDNNP *) force->kspace_match("^hdnnp", 0);
  }
  int const natoms = atom->natoms;
  int const nlocal = atom->nlocal;
  int const numK = periodic && kspacehdnnp ? kspacehdnnp->kcount : 0;
  if (gpuQeqMode == 0) {
    // Decided once by rank 0 (its device holds the matrix).
    int mode = 1;
    std::string reason;
    if (periodic && (!kspacehdnnp || !kspacehdnnp->ewaldflag)) {
      mode = -1;
      reason = "PPPM";
    } else if (periodic && domain->triclinic) {
      mode = -1;
      reason = "triclinic box";
    } else if (natoms > directMaxAtoms) {
      mode = -1;
      reason = "more than " + std::to_string(directMaxAtoms) + " atoms";
    } else if (me == 0 && (comSize > 1 ? comSize + 1 : 1)
                          * nnp::GpuChargeEquilibration::memoryUsage(natoms, numK)
               > nnp::gpuDefaultCacheBudget()) {
      mode = -1;
      reason = "matrix exceeds the memory budget";
    }
    MPI_Bcast(&mode, 1, MPI_INT, 0, world);
    gpuQeqMode = mode;
    if (me == 0) {
      if (mode > 0) {
        int const device = nnp::gpuCurrentDevice();
        utils::logmesg(lmp, "Charge equilibration and force Lagrange "
                       "multipliers solved directly on GPU {} ({}), matrix "
                       "{:.0f} MB.\n", device, nnp::gpuDeviceName(device),
                       nnp::GpuChargeEquilibration::memoryUsage(natoms, numK)
                       / 1048576.0);
      } else {
        utils::logmesg(lmp, "Charge equilibration not solved directly on "
                       "the GPU ({}): iterative solvers.\n", reason);
      }
    }
  }
  if (gpuQeqMode < 0) return false;
  // Solver of the active committee member (member 0: gpuQeq).
  int const member = static_cast<int>(interface.getActiveCommitteeMember());
  if (member > 0 && static_cast<int>(gpuQeqCom.size()) < member) {
    gpuQeqCom.resize(member, nullptr);
    gpuQeqStepCom.resize(member, -1);
  }
  nnp::GpuChargeEquilibration *&solver = member > 0 ? gpuQeqCom[member - 1] : gpuQeq;
  bigint &solverStep = member > 0 ? gpuQeqStepCom[member - 1] : gpuQeqStep;
  if (solverStep != update->ntimestep) factorize = true;
  // Other members: matrix of member 0 of this force evaluation, other
  // hardness (decided on all processes alike).
  bool const reuseMatrix = factorize && member > 0
                           && gpuQeqEvaluation == elecEvaluation;

  // Right-hand side (and positions, types) of all atoms by tag - 1.
  std::vector<double> b(natoms, 0.0);
  {
    std::vector<double> local(natoms, 0.0);
    for (int i = 0; i < nlocal; i++) local[atom->tag[i] - 1] = rhsLocal[i];
    MPI_Allreduce(local.data(), b.data(), natoms, MPI_DOUBLE, MPI_SUM, world);
  }
  std::vector<double> position;
  std::vector<int> types;
  if (factorize && !reuseMatrix) {
    std::vector<double> positionLocal(3 * natoms, 0.0);
    std::vector<int> typesLocal(natoms, 0);
    for (int i = 0; i < nlocal; i++) {
      int const t = atom->tag[i] - 1;
      for (int c = 0; c < 3; c++) positionLocal[3 * t + c] = atom->x[i][c] * cflength;
      typesLocal[t] = atom->type[i] - 1;
    }
    position.resize(3 * natoms);
    types.resize(natoms);
    MPI_Allreduce(positionLocal.data(), position.data(), 3 * natoms,
                  MPI_DOUBLE, MPI_SUM, world);
    MPI_Allreduce(typesLocal.data(), types.data(), natoms, MPI_INT, MPI_SUM,
                  world);
  }

  if (me == 0) {
    try {
      if (solver == nullptr) {
        solver = new nnp::GpuChargeEquilibration();
        if (member == 0) solver->setKeepMatrix(comSize > 1);
      }
      if (reuseMatrix) {
        std::vector<double> J(hardness, hardness + atom->ntypes);
        solver->factorize(*gpuQeq, J);
      } else if (factorize) {
        int const ntypes = atom->ntypes;
        std::vector<double> J(hardness, hardness + ntypes);
        std::vector<double> sigma(ntypes);
        for (int t = 0; t < ntypes; t++) sigma[t] = sigmaSqrtPi[t] / sqrt(M_PI);
        double box[3] = {0.0, 0.0, 0.0};
        double eta = 0.0;
        std::vector<double> kvector(3 * numK);
        std::vector<double> kcoeff(numK);
        if (periodic) {
          box[0] = domain->xprd * cflength;
          box[1] = domain->yprd * cflength;
          box[2] = domain->zprd * cflength;
          eta = 1.0 / kspacehdnnp->g_ewald;
          for (int k = 0; k < numK; k++) {
            kvector[3 * k + 0] = kspacehdnnp->kxvecs[k] * kspacehdnnp->unitk[0];
            kvector[3 * k + 1] = kspacehdnnp->kyvecs[k] * kspacehdnnp->unitk[1];
            kvector[3 * k + 2] = kspacehdnnp->kzvecs[k] * kspacehdnnp->unitk[2];
            kcoeff[k] = kspacehdnnp->kcoeff[k];
          }
        }
        solver->factorize(types, position, J, sigma, periodic, box, eta,
                          elecCutoff * cflength, kvector, kcoeff);
      }
      std::vector<double> x;
      solver->solve(b, constraint, x);
      std::copy(x.begin(), x.end(), solutionAll);
    } catch (std::exception const& e) {
      error->one(FLERR, e.what());
    }
  }
  MPI_Bcast(solutionAll, natoms, MPI_DOUBLE, 0, world);
  if (factorize) solverStep = update->ntimestep;
  if (factorize && member == 0) gpuQeqEvaluation = elecEvaluation;
  return true;
#else
  (void)rhsLocal;
  (void)constraint;
  (void)solutionAll;
  (void)factorize;
  return false;
#endif
}

/* ----------------------------------------------------------------------
   matrix of the iterative solvers on the GPU (GPU builds)

   When the direct solution is not used (matrix beyond the memory budget),
   the conjugate gradient solvers of the charges (fix hdnnp) and of the force
   Lagrange multipliers spend their time applying the matrix to vectors
   (FixHDNNP::QEq_df(), forceLambda_df()): reciprocal-space sums over all
   vectors k for every local atom. setupEwaldGpu() copies the matrix rows of
   the local atoms to the GPU of this process (tables exp(i k r) of
   KSpaceHDNNP::ewald_sfexp(), diagonal, real-space terms erfc_val of the
   electrostatic neighbor list) once per time step, called by fix hdnnp after
   ewald_sfexp() and the real-space terms; gradientEwaldGpu() then evaluates
   the projected gradient P (A v + b) like QEq_df() and forceLambda_df(),
   with one sum of the structure factors over all processes. Returns false if
   the matrix is applied on the CPU (Ewald summation only; memory budget).
------------------------------------------------------------------------- */

bool PairHDNNP4G::setupEwaldGpu()
{
#ifdef N2P2_GPU
  if (periodic && kspacehdnnp == nullptr) {
    kspacehdnnp = (KSpaceHDNNP *) force->kspace_match("^hdnnp", 0);
  }
  if (!periodic || kspacehdnnp == nullptr || !kspacehdnnp->ewaldflag) {
    gpuEwaldMode = -1;
    return false;
  }
  int const nlocal = atom->nlocal;
  int const natoms = atom->natoms;
  int const numK = kspacehdnnp->kcount;
  int const *tag = atom->tag;
  int const *type = atom->type;

  double const eta = 1.0 / kspacehdnnp->g_ewald;
  std::vector<int> localIndex(nlocal);
  std::vector<double> diagonal(nlocal);
  for (int i = 0; i < nlocal; i++) {
    int const t = type[i] - 1;
    localIndex[i] = tag[i] - 1;
    diagonal[i] = hardness[t] + 1.0 / sigmaSqrtPi[t]
                - 2.0 / (eta * sqrt(2.0 * M_PI));
  }
  // Same force evaluation (other committee member): only the diagonal.
  if (gpuEwald != nullptr && gpuEwaldMode > 0 &&
      gpuEwaldEvaluation == elecEvaluation) {
    try {
      gpuEwald->setDiagonal(diagonal);
    } catch (std::exception const& e) {
      error->one(FLERR, e.what());
    }
    gpuEwaldStep = update->ntimestep;
    return true;
  }

  // Real-space terms of the electrostatic neighbor list (as in QEq_df()).
  std::vector<int> rowOffset(nlocal + 1, 0);
  std::vector<int> column;
  std::vector<double> value;
  for (int i = 0; i < nlocal; i++) {
    for (int jj = 0; jj < elecList->numneigh[i]; ++jj) {
      double const val = erfc_val[i][jj];
      if (val == 0.0) continue;
      int const j = elecList->firstneigh[i][jj] & NEIGHMASK;
      column.push_back(tag[j] - 1);
      value.push_back(val);
    }
    rowOffset[i + 1] = column.size();
  }

  if (gpuEwaldMode == 0) {
    // Decided once, the same on all processes.
    int fits = nnp::GpuEwaldOperator::memoryUsage(numK, nlocal, natoms,
                                                  column.size())
               <= nnp::gpuDefaultCacheBudget() ? 1 : 0;
    int all = 0;
    MPI_Allreduce(&fits, &all, 1, MPI_INT, MPI_MIN, world);
    gpuEwaldMode = all ? 1 : -1;
    if (me == 0) {
      if (all) {
        utils::logmesg(lmp, "Charge equilibration and force Lagrange "
                       "multipliers solved by conjugate gradients with the "
                       "matrix applied on the GPU of each process ({} "
                       "reciprocal vectors).\n", numK);
      } else {
        utils::logmesg(lmp, "Charge equilibration and force Lagrange "
                       "multipliers solved by conjugate gradients on the CPU "
                       "(matrix rows exceed the GPU memory budget).\n");
      }
    }
  }
  if (gpuEwaldMode < 0) return false;

  try {
    if (gpuEwald == nullptr) gpuEwald = new nnp::GpuEwaldOperator();
    double const *cosTable = numK > 0 ? &kspacehdnnp->sfexp_rl[0][0] : nullptr;
    double const *sinTable = numK > 0 ? &kspacehdnnp->sfexp_im[0][0] : nullptr;
    gpuEwald->setup(numK, nlocal, natoms, cosTable, sinTable, natoms,
                    kspacehdnnp->kcoeff, localIndex, diagonal, rowOffset,
                    column, value);
  } catch (std::exception const& e) {
    error->one(FLERR, e.what());
  }
  gpuEwaldStep = update->ntimestep;
  gpuEwaldEvaluation = elecEvaluation;
  return true;
#else
  return false;
#endif
}

void PairHDNNP4G::gradientEwaldGpu(const gsl_vector *v, double const *bLocal,
                                   double *gradLocal, double *gradAll,
                                   gsl_vector *g)
{
#ifdef N2P2_GPU
  int const nlocal = atom->nlocal;
  int const natoms = atom->natoms;
  int const numK = kspacehdnnp->kcount;
  int const *tag = atom->tag;
  std::vector<double> vAll(natoms);
  for (int i = 0; i < natoms; i++) vAll[i] = gsl_vector_get(v, i);
  std::vector<double> sLocal(2 * numK, 0.0);
  std::vector<double> s(2 * numK, 0.0);
  std::vector<double> result(nlocal, 0.0);
  try {
    gpuEwald->structureFactors(vAll.data(), sLocal.data());
    MPI_Allreduce(sLocal.data(), s.data(), 2 * numK, MPI_DOUBLE, MPI_SUM,
                  world);
    gpuEwald->apply(s.data(), result.data());
  } catch (std::exception const& e) {
    error->one(FLERR, e.what());
  }
  double sumLocal = 0.0;
  for (int i = 0; i < nlocal; i++) {
    double const grad = result[i] + bLocal[i];
    sumLocal += grad;
    gradLocal[tag[i] - 1] = grad;
  }
  double sum = 0.0;
  MPI_Allreduce(gradLocal, gradAll, natoms, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(&sumLocal, &sum, 1, MPI_DOUBLE, MPI_SUM, world);
  for (int i = 0; i < natoms; i++) {
    gsl_vector_set(g, i, gradAll[i] - sum / natoms);
  }
#else
  (void)v;
  (void)bLocal;
  (void)gradLocal;
  (void)gradAll;
  (void)g;
#endif
}

void PairHDNNP4G::calculateElecDerivatives(double *dEelecdQ, double **f)
{
    int i,j,jmap;
    int nlocal = atom->nlocal;
    int nall = atom->natoms;
    int *tag = atom->tag;
    int *type = atom->type;

    double **x = atom->x;
    double *q = atom->q;
    double qi,qj;
    double dx,dy,dz;
    double rij,rij2,erfrij;
    double gams2;
    double sij,tij;
    double fsrij,dfsrij; // corrections due to screening

    double eta;

    if (periodic) eta = 1 / kspacehdnnp->g_ewald;

    if (periodic && kspacehdnnp->kcount > 0) {
        int kcount = kspacehdnnp->kcount;
        std::vector<double> Sq_real_loc(kcount, 0.0), Sq_imag_loc(kcount, 0.0);
        std::vector<double> Sq_real(kcount, 0.0), Sq_imag(kcount, 0.0);

        for (int kk = 0; kk < kcount; kk++) {
            for (i = 0; i < nlocal; i++) {
                Sq_real_loc[kk] += q[i] * kspacehdnnp->sfexp_rl[kk][i];
                Sq_imag_loc[kk] += q[i] * kspacehdnnp->sfexp_im[kk][i];
            }
        }
        
        MPI_Allreduce(Sq_real_loc.data(), Sq_real.data(), kcount, MPI_DOUBLE, MPI_SUM, world);
        MPI_Allreduce(Sq_imag_loc.data(), Sq_imag.data(), kcount, MPI_DOUBLE, MPI_SUM, world);

        double sqrt2eta = sqrt(2.0) * eta;
        // Reciprocal vectors in the outer loop (contiguous rows of the
        // tables, same order of the terms of each atom's sum).
        std::vector<double> recip_sum(nlocal, 0.0);
        for (int kk = 0; kk < kcount; kk++) {
            double const c = 2.0 * kspacehdnnp->kcoeff[kk];
            double const *rl = kspacehdnnp->sfexp_rl[kk];
            double const *im = kspacehdnnp->sfexp_im[kk];
            for (i = 0; i < nlocal; i++) {
                // cos(k(ri - rj)) = cos(ri)cos(rj) + sin(ri)sin(rj)
                recip_sum[i] += c * (rl[i] * Sq_real[kk] + im[i] * Sq_imag[kk]);
            }
        }
        for (i = 0; i < nlocal; i++) {
            // Add reciprocal evaluation and apply standard self-interaction correction
            dEelecdQ[i] += recip_sum[i] - q[i] * (2.0 / (sqrt2eta * sqrt(M_PI)));
        }
    }

    for (i = 0; i < nlocal; i++) {
        qi = q[i];
        if (periodic) {
            double sqrt2eta = (sqrt(2.0) * eta);
            for (int jj = 0; jj < elecList->numneigh[i]; ++jj) {
                j = elecList->firstneigh[i][jj];
                j &= NEIGHMASK;
                jmap = atom->map(tag[j]);
                qj = qall[tag[j]-1];
                dx = x[i][0] - x[j][0];
                dy = x[i][1] - x[j][1];
                dz = x[i][2] - x[j][2];
                rij2 = SQR(dx) + SQR(dy) + SQR(dz);
                rij = sqrt(rij2) * cflength;

                gams2 = gammaSqrt2[type[i]-1][type[jmap]-1];

                //double Aij = (erfc(rij / sqrt2eta) - erfc(rij / gams2)) / rij;
                double Aij = erfc_val[i][jj];

                dEelecdQ[i] += qj * Aij; // Add Aij contribution regardless of screening

                if (rij < screening_info[2])
                {
                    erfrij = erf(rij / gams2);
                    fsrij = screening_f(rij);
                    dfsrij = screening_df(rij);

                    sij = erfrij * (fsrij - 1) / rij;

                    tij = (2 / (sqrt(M_PI)*gams2) * exp(- pow(rij / gams2,2)) *
                           (fsrij - 1) + erfrij*dfsrij - erfrij*(fsrij-1)/rij) / rij2;

                    dEelecdQ[i] += qj * (sij); // Add sij contributions if inside screening cutoff

                    f[i][0] -= 0.5 * (qi * qj * dx * tij) / cfenergyElec;
                    f[i][1] -= 0.5 * (qi * qj * dy * tij) / cfenergyElec;
                    f[i][2] -= 0.5 * (qi * qj * dz * tij) / cfenergyElec;

                    f[j][0] += 0.5 * (qi * qj * dx * tij) / cfenergyElec;
                    f[j][1] += 0.5 * (qi * qj * dy * tij) / cfenergyElec;
                    f[j][2] += 0.5 * (qi * qj * dz * tij) / cfenergyElec;
                }
            }
        }else
        {
            for (j = 0; j < nall; j++)
            {
                // Retrieve position, type and charge from global arrays
                //TODO check
                dx = x[i][0] - xx[j];
                dy = x[i][1] - xy[j];
                dz = x[i][2] - xz[j];
                qj = qall[j];
                rij2 = SQR(dx) + SQR(dy) + SQR(dz);
                rij = sqrt(rij2) * cflength;

                if (rij != 0.0)
                {
                    gams2 = gammaSqrt2[type[i]-1][type_all[j]-1];

                    erfrij = erf(rij / gams2);
                    fsrij = screening_f(rij);
                    dfsrij = screening_df(rij);

                    sij = erfrij * (fsrij - 1) / rij;
                    tij = (2 / (sqrt(M_PI)*gams2) * exp(- pow(rij / gams2,2)) *
                           (fsrij - 1) + erfrij*dfsrij - erfrij*(fsrij-1)/rij) / rij2;

                    dEelecdQ[i] += qj * ((erfrij/rij) + sij);
                    f[i][0] -= qi * qj * dx * tij / cfenergyElec;
                    f[i][1] -= qi * qj * dy * tij / cfenergyElec;
                    f[i][2] -= qi * qj * dz * tij / cfenergyElec;
                }
            }
        }
    }
    kcoeff_sum = 0.0; // re-initialize to 0.0 here
}

// Calculate electrostatic forces and add to atomic force vectors
// TODO: clean-up & non-periodic
void PairHDNNP4G::calculateElecForce(double **f)
{

    int i,j,k;
    int nlocal = atom->nlocal;
    int nall = atom->natoms;
    int *tag = atom->tag;
    int *type = atom->type;

    double rij;
    double qi,qj,qk;
    double *q = atom->q;
    double **x = atom->x;
    double delr,gams2;
    double dx,dy,dz;

    double eta;

    if (periodic) eta = 1 / kspacehdnnp->g_ewald; // LAMMPS truncation

    // lambda_i * dChidr contributions are added into the force vectors in n2p2
    interface.getForcesChi(forceLambda_all, f);

    if (periodic && kspacehdnnp->kcount > 0) {
        int kcount = kspacehdnnp->kcount;
        std::vector<double> Sq_real_loc(kcount, 0.0), Sq_imag_loc(kcount, 0.0);
        std::vector<double> Sl_real_loc(kcount, 0.0), Sl_imag_loc(kcount, 0.0);

        // Calculate local structure factors
        for (int kk = 0; kk < kcount; kk++) {
            for (i = 0; i < nlocal; i++) {
                double cos_kr = kspacehdnnp->sfexp_rl[kk][i];
                double sin_kr = kspacehdnnp->sfexp_im[kk][i];
                
                Sq_real_loc[kk] += q[i] * cos_kr;
                Sq_imag_loc[kk] += q[i] * sin_kr;
                Sl_real_loc[kk] += forceLambda[i] * cos_kr;
                Sl_imag_loc[kk] += forceLambda[i] * sin_kr;
            }
        }

        std::vector<double> Sq_real(kcount, 0.0), Sq_imag(kcount, 0.0);
        std::vector<double> Sl_real(kcount, 0.0), Sl_imag(kcount, 0.0);

        // Reduce to global structure factors
        MPI_Allreduce(Sq_real_loc.data(), Sq_real.data(), kcount, MPI_DOUBLE, MPI_SUM, world);
        MPI_Allreduce(Sq_imag_loc.data(), Sq_imag.data(), kcount, MPI_DOUBLE, MPI_SUM, world);
        MPI_Allreduce(Sl_real_loc.data(), Sl_real.data(), kcount, MPI_DOUBLE, MPI_SUM, world);
        MPI_Allreduce(Sl_imag_loc.data(), Sl_imag.data(), kcount, MPI_DOUBLE, MPI_SUM, world);

        double cfac = cflength / cfenergyElec;

        // Calculate analytical reciprocal forces, reciprocal vectors in the
        // outer loop (contiguous rows of the tables, same order of the terms
        // of each atom's sums).
        std::vector<double> fr(3 * nlocal, 0.0);
        for (int kk = 0; kk < kcount; kk++) {
            double const kx = kspacehdnnp->kxvecs[kk] * kspacehdnnp->unitk[0];
            double const ky = kspacehdnnp->kyvecs[kk] * kspacehdnnp->unitk[1];
            double const kz = kspacehdnnp->kzvecs[kk] * kspacehdnnp->unitk[2];
            double const c = 2.0 * kspacehdnnp->kcoeff[kk] * cfac;
            double const *rl = kspacehdnnp->sfexp_rl[kk];
            double const *im = kspacehdnnp->sfexp_im[kk];
            for (i = 0; i < nlocal; i++) {
                double cos_kri = rl[i];
                double sin_kri = im[i];

                double cos_term = forceLambda[i] * Sq_real[kk] + q[i] * (Sl_real[kk] + Sq_real[kk]);
                double sin_term = forceLambda[i] * Sq_imag[kk] + q[i] * (Sl_imag[kk] + Sq_imag[kk]);

                double sin_kdr_sum = sin_kri * cos_term - cos_kri * sin_term;
                double force_k = c * sin_kdr_sum;

                fr[3 * i + 0] += force_k * kx;
                fr[3 * i + 1] += force_k * ky;
                fr[3 * i + 2] += force_k * kz;
            }
        }
        for (i = 0; i < nlocal; i++) {
            f[i][0] += fr[3 * i + 0];
            f[i][1] += fr[3 * i + 1];
            f[i][2] += fr[3 * i + 2];
        }
    }

   for (i = 0; i < nlocal; i++) {
        qi = q[i];
        double lambdai = forceLambda[i];

        if (periodic) {
            double sqrt2eta = (sqrt(2.0) * eta);
            
            for (int jj = 0; jj < elecList->numneigh[i]; ++jj) {
                k = elecList->firstneigh[i][jj];
                k &= NEIGHMASK;
                int jmap = atom->map(tag[k]);
                qk = qall[tag[k]-1];
                double lambdak = forceLambda_all[tag[k]-1];
                dx = x[i][0] - x[k][0];
                dy = x[i][1] - x[k][1];
                dz = x[i][2] - x[k][2];
                double rij2 = SQR(dx) + SQR(dy) + SQR(dz);
                rij = sqrt(rij2) * cflength;

                if (rij < elecCutoff * cflength) {
                    gams2 = gammaSqrt2[type[i]- 1][type[jmap]-1];
                    
                    delr = (2.0 / sqrt(M_PI) * (-exp(-pow(rij / sqrt2eta, 2)) / sqrt2eta 
                                                + exp(-pow(rij / gams2, 2)) / gams2)
                            - 1.0 / rij * (erfc(rij / sqrt2eta) - erfc(rij / gams2))) / rij2;
                            
                    double dAdrx = dx * delr;
                    double dAdry = dy * delr;
                    double dAdrz = dz * delr;

                    f[i][0] -= 0.5 * (lambdai * qk + lambdak * qi + qk * qi) * dAdrx / cfenergyElec;
                    f[i][1] -= 0.5 * (lambdai * qk + lambdak * qi + qk * qi) * dAdry / cfenergyElec;
                    f[i][2] -= 0.5 * (lambdai * qk + lambdak * qi + qk * qi) * dAdrz / cfenergyElec;

                    f[k][0] += 0.5 * (lambdai * qk + lambdak * qi + qk * qi) * dAdrx / cfenergyElec;
                    f[k][1] += 0.5 * (lambdai * qk + lambdak * qi + qk * qi) * dAdry / cfenergyElec;
                    f[k][2] += 0.5 * (lambdai * qk + lambdak * qi + qk * qi) * dAdrz / cfenergyElec;
                }
            }
        } else {
            // Over all atoms in the system
            for (j = 0; j < nall; j++) {
                double jt0 = 0;
                double jt1 = 0;
                double jt2 = 0;
                //qj = q[j];
                qj = qall[j];
                if (tag[i] - 1 == j) {
                    // We have to loop over all atoms once again to calculate dAdrQ terms
                    for (k = 0; k < nall; k++) {
                        //qk = q[k];
                        qk = qall[k];
                        //dx = x[i][0] - x[k][0];
                        dx = x[i][0] - xx[k];
                        //dy = x[i][1] - x[k][1];
                        dy = x[i][1] - xy[k];
                        //dz = x[i][2] - x[k][2];
                        dz = x[i][2] - xz[k];
                        double rij2 = SQR(dx) + SQR(dy) + SQR(dz);
                        rij = sqrt(rij2) * cflength;

                        if (rij != 0.0)
                        {
                            //gams2 = gammaSqrt2[type[i]-1][type[k]-1];
                            gams2 = gammaSqrt2[type[i]-1][type_all[k]-1];
                            delr = (2 / (sqrt(M_PI) * gams2) * exp(-pow(rij / gams2, 2)) - erf(rij / gams2) / rij);

                            jt0 += (dx / rij2) * delr * qk;
                            jt1 += (dy / rij2) * delr * qk;
                            jt2 += (dz / rij2) * delr * qk;
                        }
                    }
                } else {
                    //TODO
                    //dx = x[i][0] - x[j][0];
                    dx = x[i][0] - xx[j];
                    //dy = x[i][1] - x[j][1];
                    dy = x[i][1] - xy[j];
                    //dz = x[i][2] - x[j][2];
                    dz = x[i][2] - xz[j];
                    double rij2 = SQR(dx) + SQR(dy) + SQR(dz);
                    rij = sqrt(rij2) * cflength;

                    //gams2 = gammaSqrt2[type[i]-1][type[j]-1];
                    gams2 = gammaSqrt2[type[i]-1][type_all[j]-1];
                    delr = (2 / (sqrt(M_PI) * gams2) * exp(-pow(rij / gams2, 2)) - erf(rij / gams2) / rij);

                    jt0 = (dx / rij2) * delr * qi;
                    jt1 = (dy / rij2) * delr * qi;
                    jt2 = (dz / rij2) * delr * qi;
                }
                f[i][0] -= (forceLambda_all[j] * (jt0) + 0.5 * qj * jt0) / cfenergyElec;
                f[i][1] -= (forceLambda_all[j] * (jt1) + 0.5 * qj * jt1) / cfenergyElec;
                f[i][2] -= (forceLambda_all[j] * (jt2) + 0.5 * qj * jt2) / cfenergyElec;
            }
        }
    }
}

// Calculate screening function
// TODO : add other function types
double PairHDNNP4G::screening_f(double r)
{
    double x;

    if (r >= screening_info[2]) return 1.0;
    else if (r <= screening_info[1]) return 0.0;
    else
    {
        x = (r-screening_info[1])*screening_info[3];
        return 1.0 - 0.5*(cos(M_PI*x)+1);
    }
}

// Calculate derivative of the screening function
// TODO : add other function types
double PairHDNNP4G::screening_df(double r) {

    double x;

    if (r >= screening_info[2] || r <= screening_info[1]) return 0.0;
    else {
        x = (r - screening_info[1]) * screening_info[3];
        return -screening_info[3] * (-M_PI_2 * sin(M_PI * x));
    }
}

// Check for periodicity
void PairHDNNP4G::isPeriodic()
{
    if (domain->nonperiodic == 0) periodic = true;
    else                          periodic = false;
}






