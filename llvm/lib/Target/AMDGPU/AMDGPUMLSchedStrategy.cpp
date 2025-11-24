//===-- AMDGPUMLSchedStrategy.cpp - ML-focused Scheduler Strategy ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// \file
// ML-focused scheduling strategy for AMDGPU.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUMLSchedStrategy.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/CodeGen/MachineScheduler.h"

#define DEBUG_TYPE "machine-scheduler"

using namespace llvm;

static bool isTDMInstruction(unsigned Opc) {
  return Opc == AMDGPU::TENSOR_LOAD_TO_LDS ||
         Opc == AMDGPU::TENSOR_LOAD_TO_LDS_gfx1250 ||
         Opc == AMDGPU::TENSOR_LOAD_TO_LDS_D2 ||
         Opc == AMDGPU::TENSOR_LOAD_TO_LDS_D2_gfx1250 ||
         Opc == AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32 ||
         Opc == AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32_gfx1250 ||
         Opc == AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32_SADDR ||
         Opc == AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32_SADDR_gfx1250;
}

AMDGPUMLSchedStrategy::AMDGPUMLSchedStrategy(const MachineSchedContext *C)
    : GCNSchedStrategy(C) {
  SchedStages.push_back(GCNSchedStageID::ILPInitialSchedule);
  SchedStages.push_back(GCNSchedStageID::PreRARematerialize);
  // Use more accurate GCN pressure trackers.
  UseGCNTrackers = false;
}

void AMDGPUMLSchedStrategy::initialize(ScheduleDAGMI *DAG) {
  GCNSchedStrategy::initialize(DAG);

  const MCSchedModel &SM = MF->getSubtarget().getSchedModel();
  unsigned NumPR = SM.getNumProcResourceKinds();
  HWUInfo.resize(NumPR);
  for (unsigned I = 0; I < NumPR; I++) {
    HWUInfo[I].setRes(SM.getProcResource(I));
  }
  CriticalResourceIdx = NumPR + 1;
}

static bool shouldCheckPending(SchedBoundary &Zone,
                               const TargetSchedModel *SchedModel) {
  return true;

  // FIXME -- enable this method, need to share flag
  // bool HasBufferedModel =
  //    SchedModel->hasInstrSchedModel() && SchedModel->getMicroOpBufferSize();
  // unsigned Combined = Zone.Available.size() + Zone.Pending.size();
  // return true; //Combined <= PendingQueueLimit && HasBufferedModel;
}

static SUnit *pickOnlyChoice(SchedBoundary &Zone,
                             const TargetSchedModel *SchedModel) {
  // pickOnlyChoice() releases pending instructions and checks for new hazards.
  SUnit *OnlyChoice = Zone.pickOnlyChoice();
  if (!shouldCheckPending(Zone, SchedModel) || Zone.Pending.empty())
    return OnlyChoice;

  return nullptr;
}

void AMDGPUMLSchedStrategy::schedNode(SUnit *SU, bool IsTopNode) {
  auto MI = SU->getInstr();
  const SIInstrInfo *SII = reinterpret_cast<const SIInstrInfo *>(DAG->TII);

  if (SchedModel && SchedModel->hasInstrSchedModel()) {
    const MCSchedClassDesc *SC = DAG->getSchedClass(SU);
    for (TargetSchedModel::ProcResIter
             PI = SchedModel->getWriteProcResBegin(SC),
             PE = SchedModel->getWriteProcResEnd(SC);
         PI != PE; ++PI) {
      HWUInfo[PI->ProcResourceIdx].schedule(SU, PI->ReleaseAtCycle);
    }

    updateCriticalResource();

    if (SII->isMFMAorWMMA(*MI)) {
      SchedMFMA.push_back(SU);
    }
    if (SII->isDS(*MI) && MI->mayLoad()) {
      SchedDSR.push_back(SU);
    }
  }

  GCNSchedStrategy::schedNode(SU, IsTopNode);
}

void AMDGPUMLSchedStrategy::updateCriticalResource() {
  unsigned MaxCycles = 0;

  unsigned I = 0;
  bool Updated = false;

  for (auto &HWUI : HWUInfo) {
    if (I == 4) {
      I++;
      continue;
    }
    if (HWUI.getTotalCycles() > MaxCycles) {
      assert(HWUI.getProcRes() && "Missing resource?");
      CriticalResourceIdx = I;
      MaxCycles = HWUI.getTotalCycles();
    }
    I++;
  }
  unsigned SecondaryCycles = 0;
  I = 0;

  for (auto &HWUI : HWUInfo) {
    if (I == 4) {
      I++;
      continue;
    }
    if (HWUI.getTotalCycles() > SecondaryCycles &&
        HWUI.getTotalCycles() <= MaxCycles && CriticalResourceIdx != I) {
      assert(HWUI.getProcRes() && "Missing resource?");
      SecondaryResourceIdx = I;
      Updated = true;
      SecondaryCycles = HWUI.getTotalCycles();
    }
    I++;
  }

  if (!Updated) {
    SecondaryResourceIdx = CriticalResourceIdx;
  }
}

void AMDGPUMLSchedStrategy::collectUse() {
  CollectedUse = true;
  SchedDSR.clear();
  SchedMFMA.clear();

  if (!SchedModel || !SchedModel->hasInstrSchedModel())
    return;

  for (auto &SU : DAG->SUnits) {
    const MCSchedClassDesc *SC = DAG->getSchedClass(&SU);
    for (TargetSchedModel::ProcResIter
             PI = SchedModel->getWriteProcResBegin(SC),
             PE = SchedModel->getWriteProcResEnd(SC);
         PI != PE; ++PI) {
      auto Opc = SU.getInstr()->getOpcode();
      bool IsDMA = isTDMInstruction(Opc);
      unsigned Latency = IsDMA ? SU.Latency : PI->ReleaseAtCycle;
      HWUInfo[PI->ProcResourceIdx].insert(&SU, Latency);
    }
  }

  updateCriticalResource();
}

bool AMDGPUMLSchedStrategy::tryCriticalResource(SchedCandidate &TryCand,
                                                SchedCandidate &Cand,
                                                SchedBoundary *Zone) const {
  if (CriticalResourceIdx == SchedModel->getNumProcResourceKinds() + 1)
    return false;

  unsigned MaxAvailableLat = Zone->findMaxLatency(Zone->Available.elements());

  HardwareUnitInfo HWUI = HWUInfo[CriticalResourceIdx];
  unsigned CriticalUsage = HWUI.getTotalCycles();

  if (MaxAvailableLat > CriticalUsage)
    return false;

  bool CandUsesCrit = HWUI.contains(Cand.SU);
  bool TryCandUsesCrit = HWUI.contains(TryCand.SU);

  if (!CandUsesCrit && !TryCandUsesCrit)
    return false;

  if (CandUsesCrit && !TryCandUsesCrit) {
    if (Cand.Reason > RegCritical)
      Cand.Reason = RegCritical;
    return true;
  }

  if (!CandUsesCrit && TryCandUsesCrit) {
    TryCand.Reason = RegCritical;
    return true;
  }

  if (SecondaryResourceIdx != CriticalResourceIdx &&
      tryCriticalResourceDependency(TryCand, Cand, Zone,
                                    SecondaryResourceIdx)) {
    return true;
  }

  if (HWUI.isHigherPriority(Cand.SU, TryCand.SU)) {
    if (Cand.Reason > RegCritical)
      Cand.Reason = RegCritical;
    return true;
  }

  TryCand.Reason = RegCritical;
  return true;
}

bool AMDGPUMLSchedStrategy::tryCriticalResourceDependency(
    SchedCandidate &TryCand, SchedCandidate &Cand, SchedBoundary *Zone,
    unsigned ResourceIdx) const {
  if (ResourceIdx == SchedModel->getNumProcResourceKinds() + 1)
    return false;

  unsigned MaxAvailableLat = Zone->findMaxLatency(Zone->Available.elements());
  HardwareUnitInfo HWUI = HWUInfo[ResourceIdx];
  unsigned CriticalUsage = HWUI.getTotalCycles();

  if (MaxAvailableLat > CriticalUsage)
    return false;

  auto *TargetSU = HWUI.getNextTargetSU();
  if (!TargetSU)
    return false;

  bool CandEnables = DAG->IsReachable(TargetSU, Cand.SU);
  bool TryCandEnables = DAG->IsReachable(TargetSU, TryCand.SU);

  if (!CandEnables && !TryCandEnables)
    return false;

  if (CandEnables && !TryCandEnables) {
    if (Cand.Reason > RegCritical)
      Cand.Reason = RegCritical;

    return true;
  }

  if (!CandEnables && TryCandEnables) {
    TryCand.Reason = RegCritical;
    return true;
  }

  // Both enable, prefer the critical path.
  bool CandHeight = Cand.SU->getHeight();
  bool TryCandHeight = TryCand.SU->getHeight();

  if (CandHeight > TryCandHeight) {
    if (Cand.Reason > RegCritical)
      Cand.Reason = RegCritical;

    return true;
  }

  if (CandHeight < TryCandHeight) {
    TryCand.Reason = RegCritical;
    return true;
  }

  // Same critical path, just prefer original candidate.
  if (Cand.Reason > RegCritical)
    Cand.Reason = RegCritical;

  return true;
}

unsigned
AMDGPUMLSchedStrategy::getLatencyStallCycles(SUnit *SU,
                                             unsigned CurrCycle) const {
  unsigned ReadyCycle = SU->TopReadyCycle;
  auto *MI = SU->getInstr();
  const SIInstrInfo *SII = reinterpret_cast<const SIInstrInfo *>(DAG->TII);

  if (SII->isDS(*MI) && MI->mayLoad()) {
    if (SchedDSR.size() >= 8) {
      unsigned TopOfFIFO = SchedDSR.size() - 8;
      unsigned TopOfFIFOIssue = SchedDSR[TopOfFIFO]->TopReadyCycle;
      // TODO -- should be release at cycle.
      ReadyCycle = std::max(TopOfFIFOIssue + 20, ReadyCycle);
    }
  }

  else if (SII->isMFMAorWMMA(*MI) && SchedMFMA.size()) {
    auto PrevMFMA = SchedMFMA[SchedMFMA.size() - 1];
    unsigned PrevMFMAIssue = PrevMFMA->TopReadyCycle;
    ReadyCycle = std::max(PrevMFMAIssue + PrevMFMA->Latency, ReadyCycle);
  }

  if (ReadyCycle > CurrCycle)
    return ReadyCycle - CurrCycle;
  return 0;
}

bool AMDGPUMLSchedStrategy::tryPendingCandidate(SchedCandidate &Cand,
                                                SchedCandidate &TryCand,
                                                SchedBoundary *Zone) const {
  // Initialize the candidate if needed.
  if (!Cand.isValid()) {
    TryCand.Reason = NodeOrder;
    return true;
  }

  // Bias PhysReg Defs and copies to their uses and defined respectively.
  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;

  // Avoid exceeding the target's limit.
  /*if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                  RegExcess, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  // Avoid increasing the max critical pressure in the scheduled region.
  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.CriticalMax, Cand.RPDelta.CriticalMax,
                  TryCand, Cand, RegCritical, TRI, DAG->MF))
    return TryCand.Reason != NoCand;*/

  bool SameBoundary = Zone != nullptr;
  if (SameBoundary) {
    // Prioritize instructions that read unbuffered resources by stall cycles.
    if (tryLess(getLatencyStallCycles(TryCand.SU, Zone->getCurrCycle()),
                getLatencyStallCycles(Cand.SU, Zone->getCurrCycle()), TryCand,
                Cand, Stall))
      return TryCand.Reason != NoCand;

    if (tryCriticalResource(TryCand, Cand, Zone)) {
      return TryCand.Reason != NoCand;
    }
  }

  return false;
}

bool AMDGPUMLSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                         SchedCandidate &TryCand,
                                         SchedBoundary *Zone) const {
  // Initialize the candidate if needed.
  if (!Cand.isValid()) {
    TryCand.Reason = FirstValid;
    return true;
  }

  // Bias PhysReg Defs and copies to their uses and defined respectively.
  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;

  // Avoid exceeding the target's limit.
  /*
  if (DAG->isTrackingPressure() && tryPressure(TryCand.RPDelta.Excess,
                                               Cand.RPDelta.Excess,
                                               TryCand, Cand, RegExcess, TRI,
                                               DAG->MF))
    return TryCand.Reason != NoCand;

  // Avoid increasing the max critical pressure in the scheduled region.
  if (DAG->isTrackingPressure() && tryPressure(TryCand.RPDelta.CriticalMax,
                                               Cand.RPDelta.CriticalMax,
                                               TryCand, Cand, RegCritical, TRI,
                                               DAG->MF))
    return TryCand.Reason != NoCand;
*/
  // We only compare a subset of features when comparing nodes between
  // Top and Bottom boundary. Some properties are simply incomparable, in many
  // other instances we should only override the other boundary if something
  // is a clear good pick on one boundary. Skip heuristics that are more
  // "tie-breaking" in nature.
  bool SameBoundary = Zone != nullptr;
  if (SameBoundary) {

    // Prioritize instructions that read unbuffered resources by stall cycles.
    if (tryLess(getLatencyStallCycles(TryCand.SU, Zone->getCurrCycle()),
                getLatencyStallCycles(Cand.SU, Zone->getCurrCycle()), TryCand,
                Cand, Stall))
      return TryCand.Reason != NoCand;

    if (tryCriticalResource(TryCand, Cand, Zone)) {
      return TryCand.Reason != NoCand;
    }

    // For loops that are acyclic path limited, aggressively schedule for
    // latency. Within an single cycle, whenever CurrMOps > 0, allow normal
    // heuristics to take precedence.
    if (Rem.IsAcyclicLatencyLimited && !Zone->getCurrMOps() &&
        tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    if (tryCriticalResourceDependency(TryCand, Cand, Zone,
                                      CriticalResourceIdx)) {
      return TryCand.Reason != NoCand;
    }
  }

  // Keep clustered nodes together to encourage downstream peephole
  // optimizations which may reduce resource requirements.
  //
  // This is a best effort to set things up for a post-RA pass. Optimizations
  // like generating loads of multiple registers should ideally be done within
  // the scheduler pass by combining the loads during DAG postprocessing.
  unsigned CandZoneCluster = getClusterID(Cand.AtTop);
  unsigned TryCandZoneCluster = getClusterID(TryCand.AtTop);
  bool CandIsClusterSucc =
      isTheSameCluster(CandZoneCluster, Cand.SU->ParentClusterIdx);
  bool TryCandIsClusterSucc =
      isTheSameCluster(TryCandZoneCluster, TryCand.SU->ParentClusterIdx);

  if (tryGreater(TryCandIsClusterSucc, CandIsClusterSucc, TryCand, Cand,
                 Cluster))
    return TryCand.Reason != NoCand;

  if (SameBoundary) {
    // Weak edges are for clustering and other constraints.
    if (tryLess(getWeakLeft(TryCand.SU, TryCand.AtTop),
                getWeakLeft(Cand.SU, Cand.AtTop), TryCand, Cand, Weak))
      return TryCand.Reason != NoCand;
  }

  // Avoid increasing the max pressure of the entire region.
  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.CurrentMax, Cand.RPDelta.CurrentMax, TryCand,
                  Cand, RegMax, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  if (SameBoundary) {
    // Avoid critical resource consumption and balance the schedule.
    TryCand.initResourceDelta(DAG, SchedModel);
    if (tryLess(TryCand.ResDelta.CritResources, Cand.ResDelta.CritResources,
                TryCand, Cand, ResourceReduce)) {
      return TryCand.Reason != NoCand;
    }
    if (tryGreater(TryCand.ResDelta.DemandedResources,
                   Cand.ResDelta.DemandedResources, TryCand, Cand,
                   ResourceDemand)) {
      return TryCand.Reason != NoCand;
    }

    // Avoid serializing long latency dependence chains.
    // For acyclic path limited loops, latency was already checked above.
    if (!RegionPolicy.DisableLatencyHeuristic && TryCand.Policy.ReduceLatency &&
        !Rem.IsAcyclicLatencyLimited && tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    // Fall through to original instruction order.
    if ((Zone->isTop() && TryCand.SU->NodeNum < Cand.SU->NodeNum) ||
        (!Zone->isTop() && TryCand.SU->NodeNum > Cand.SU->NodeNum)) {
      TryCand.Reason = NodeOrder;
      return true;
    }
  }

  return false;
}

void AMDGPUMLSchedStrategy::pickNodeFromQueue(
    SchedBoundary &Zone, const CandPolicy &ZonePolicy,
    const RegPressureTracker &RPTracker, SchedCandidate &Cand, bool &IsPending,
    bool IsBottomUp) {
  const SIRegisterInfo *SRI = static_cast<const SIRegisterInfo *>(TRI);
  ArrayRef<unsigned> Pressure = RPTracker.getRegSetPressureAtPos();
  unsigned SGPRPressure = 0;
  unsigned VGPRPressure = 0;
  IsPending = false;
  if (DAG->isTrackingPressure()) {
    if (!UseGCNTrackers) {
      SGPRPressure = Pressure[AMDGPU::RegisterPressureSets::SReg_32];
      VGPRPressure = Pressure[AMDGPU::RegisterPressureSets::VGPR_32];
    } else {
      GCNRPTracker *T = IsBottomUp
                            ? static_cast<GCNRPTracker *>(&UpwardTracker)
                            : static_cast<GCNRPTracker *>(&DownwardTracker);
      SGPRPressure = T->getPressure().getSGPRNum();
      VGPRPressure = T->getPressure().getArchVGPRNum();
    }
  }
  LLVM_DEBUG(dbgs() << "Available Q:\n");
  ReadyQueue &AQ = Zone.Available;
  for (SUnit *SU : AQ) {
    SchedCandidate TryCand(ZonePolicy);
    initCandidate(TryCand, SU, Zone.isTop(), RPTracker, SRI, SGPRPressure,
                  VGPRPressure, IsBottomUp);
    // Pass SchedBoundary only when comparing nodes from the same boundary.
    SchedBoundary *ZoneArg = Cand.AtTop == TryCand.AtTop ? &Zone : nullptr;
    tryCandidate(Cand, TryCand, ZoneArg);
    if (TryCand.Reason != NoCand) {
      // Initialize resource delta if needed in case future heuristics query it.
      if (TryCand.ResDelta == SchedResourceDelta())
        TryCand.initResourceDelta(Zone.DAG, SchedModel);
      LLVM_DEBUG(printCandidateDecision(Cand, TryCand));
      Cand.setBest(TryCand);
    } else {
      printCandidateDecision(TryCand, Cand);
    }
  }

  if (!shouldCheckPending(Zone, SchedModel))
    return;

  LLVM_DEBUG(dbgs() << "Pending Q:\n");
  ReadyQueue &PQ = Zone.Pending;
  for (SUnit *SU : PQ) {
    SchedCandidate TryCand(ZonePolicy);
    initCandidate(TryCand, SU, Zone.isTop(), RPTracker, SRI, SGPRPressure,
                  VGPRPressure, IsBottomUp);
    // Pass SchedBoundary only when comparing nodes from the same boundary.
    SchedBoundary *ZoneArg = Cand.AtTop == TryCand.AtTop ? &Zone : nullptr;
    AMDGPUMLSchedStrategy::tryPendingCandidate(Cand, TryCand, ZoneArg);
    if (TryCand.Reason != NoCand) {
      // Initialize resource delta if needed in case future heuristics query it.
      if (TryCand.ResDelta == SchedResourceDelta())
        TryCand.initResourceDelta(Zone.DAG, SchedModel);
      LLVM_DEBUG(printCandidateDecision(Cand, TryCand));
      IsPending = true;
      Cand.setBest(TryCand);
    } else {
      printCandidateDecision(TryCand, Cand);
    }
  }
}

SUnit *AMDGPUMLSchedStrategy::pickNode(bool &IsTopNode) {
  if (!CollectedUse)
    collectUse();

  if (DAG->top() == DAG->bottom()) {
    assert(Top.Available.empty() && Top.Pending.empty() &&
           Bot.Available.empty() && Bot.Pending.empty() && "ReadyQ garbage");
    return nullptr;
  }
  bool PickedPending;
  SUnit *SU;
  do {
    PickedPending = false;
    if (RegionPolicy.OnlyTopDown) {
      SU = pickOnlyChoice(Top, SchedModel);
      if (!SU) {
        CandPolicy NoPolicy;
        TopCand.reset(NoPolicy);
        pickNodeFromQueue(Top, TopCand.Policy, DAG->getTopRPTracker(), TopCand,
                          PickedPending,
                          /*IsBottomUp=*/false);
        assert(TopCand.Reason != NoCand && "failed to find a candidate");
        SU = TopCand.SU;
      }
      IsTopNode = true;
    } else if (RegionPolicy.OnlyBottomUp) {
      SU = pickOnlyChoice(Bot, SchedModel);
      if (!SU) {
        CandPolicy NoPolicy;
        BotCand.reset(NoPolicy);
        pickNodeFromQueue(Bot, BotCand.Policy, DAG->getBotRPTracker(), BotCand,
                          PickedPending,
                          /*IsBottomUp=*/true);
        assert(BotCand.Reason != NoCand && "failed to find a candidate");
        SU = BotCand.SU;
      }
      IsTopNode = false;
    } else {
      SU = pickNodeBidirectional(IsTopNode, PickedPending);
    }
  } while (SU->isScheduled);

  if (PickedPending) {
    unsigned ReadyCycle = IsTopNode ? SU->TopReadyCycle : SU->BotReadyCycle;
    SchedBoundary &Zone = IsTopNode ? Top : Bot;
    unsigned CurrentCycle = Zone.getCurrCycle();
    if (ReadyCycle > CurrentCycle)
      Zone.bumpCycle(ReadyCycle);

    // FIXME: checkHazard() doesn't give information about which cycle the
    // hazard will resolve so just keep bumping the cycle by 1. This could be
    // made more efficient if checkHazard() returned more details.
    while (Zone.checkHazard(SU))
      Zone.bumpCycle(Zone.getCurrCycle() + 1);

    Zone.releasePending();
  }

  if (SU->isTopReady())
    Top.removeReady(SU);
  if (SU->isBottomReady())
    Bot.removeReady(SU);

  return SU;
}

AMDGPUMLPostSchedStrategy::AMDGPUMLPostSchedStrategy(
    const MachineSchedContext *C)
    : PostGenericScheduler(C) {}

bool AMDGPUMLPostSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                             SchedCandidate &TryCand) {
  // Initialize the candidate if needed.
  if (!Cand.isValid()) {
    TryCand.Reason = FirstValid;
    return true;
  }


  #if 0
  // Prefer WMMA if there is no hazard.
  if (Cand.SU && Cand.SU->getInstr() && TryCand.SU &&
      TryCand.SU->getInstr()) {
    const SIInstrInfo *SII = reinterpret_cast<const SIInstrInfo *>(DAG->TII);
    bool CandIsWMMA = SII->isMFMAorWMMA(*Cand.SU->getInstr());
    bool TryCandIsWMMA = SII->isMFMAorWMMA(*TryCand.SU->getInstr());

    if (CandIsWMMA != TryCandIsWMMA) {
      if (TryCandIsWMMA) {
        TryCand.Reason = ResourceDemand;
        return true;
      }

      Cand.Reason = ResourceDemand;
      return false;
    }
  }
  # endif

  // Fall through to original instruction order.
  if (TryCand.SU->NodeNum < Cand.SU->NodeNum) {
    TryCand.Reason = NodeOrder;
    return true;
  }

  return false;
}

// GCNAttentionSchedStrategy Implementation

static cl::opt<int> OptTDMPriorityWeight(
  "amdgpu-tdm-priority", cl::init(50000), cl::Hidden,
  cl::desc("Base priority score for TDM instructions"));

static cl::opt<int> OptWMMAPriorityWeight(
  "amdgpu-wmma-priority", cl::init(5000), cl::Hidden,
  cl::desc("Base priority score for WMMA instructions"));

static cl::opt<int> OptDSLoadPriorityWeight(
  "amdgpu-dsload-priority", cl::init(5000), cl::Hidden,
  cl::desc("Base priority score for DS_LOAD instructions"));

static cl::opt<int> OptVALUPriorityWeight(
  "amdgpu-valu-priority", cl::init(1000), cl::Hidden,
  cl::desc("Base priority score for VALU instructions"));

static cl::opt<int> OptSALUPriorityWeight(
  "amdgpu-salu-priority", cl::init(200), cl::Hidden,
  cl::desc("Base priority score for SALU instructions"));

static cl::opt<int> OptHazardPenalty(
  "amdgpu-hazard-penalty", cl::init(-800), cl::Hidden,
  cl::desc("Penalty per stall cycle"));

static cl::opt<int> OptAffinityBonus(
  "amdgpu-affinity-bonus", cl::init(2000), cl::Hidden,
  cl::desc("Bonus for instructions feeding the same successor as the last scheduled one"));

static cl::opt<int> OptPredecessorBonusPending(
  "amdgpu-pred-bonus-pending", cl::init(5000), cl::Hidden,
  cl::desc("Bonus for instructions enabling pending TDM/WMMA"));

static cl::opt<int> OptTDMReachabilityBonus(
  "amdgpu-tdm-reach-bonus", cl::init(4000), cl::Hidden,
  cl::desc("Base bonus for TDM reachability (recursive predecessor score)"));

// Co-execution window scoring options
static cl::opt<int> OptCoExecWMMAStallPenalty(
  "amdgpu-coexec-wmma-penalty", cl::init(-500), cl::Hidden,
  cl::desc("Penalty per remaining cycle when scheduling WMMA in co-exec window"));

static cl::opt<int> OptCoExecDSLoadBonus(
  "amdgpu-coexec-dsload-bonus", cl::init(2500), cl::Hidden,
  cl::desc("Bonus for DS_LOAD during WMMA co-exec window"));

static cl::opt<int> OptCoExecVALUBonus(
  "amdgpu-coexec-valu-bonus", cl::init(2000), cl::Hidden,
  cl::desc("Bonus for VALU during WMMA co-exec window"));

AttentionScoreWeights AttentionScoreWeights::getDefaultWeights() {
  return {
    {OptTDMPriorityWeight, OptWMMAPriorityWeight, OptDSLoadPriorityWeight,
     OptVALUPriorityWeight, OptSALUPriorityWeight, 0},
    OptHazardPenalty,
    OptPredecessorBonusPending,
    OptAffinityBonus,
    OptTDMReachabilityBonus
  };
}

GCNAttentionSchedStrategy::GCNAttentionSchedStrategy(const MachineSchedContext *C)
    : AMDGPUMLSchedStrategy(C) {
  Weights = AttentionScoreWeights::getDefaultWeights();
}

void GCNAttentionSchedStrategy::initialize(ScheduleDAGMI *DAG) {
  AMDGPUMLSchedStrategy::initialize(DAG);

  IsTDMLoop = detectTDMPattern(DAG);

  UnwaitedDSReads.clear();
  WaitCntScoreCache.clear();

  TDMReachability.clear();

  if (IsTDMLoop) {
    RegionPolicy.OnlyTopDown = true;
    RegionPolicy.OnlyBottomUp = false;

    const GCNSubtarget &ST = DAG->MF.getSubtarget<GCNSubtarget>();
    CurrentOccupancy = estimateOccupancy(DAG, ST);
    CycleTarget = estimateTargetCycles(DAG);

    NodeClassCache.clear();
    ScheduledInstructions.clear();
    ScheduledClasses.clear();

    auto ComputeTDMReachability = [&]() {
      const int MaxDepth = 8;
      const float BaseBonus = (float)Weights.TDMReachabilityBonus;

      for (SUnit *TDM : TDMInstructions) {
        SmallPtrSet<SUnit *, 32> Visited;
        std::vector<std::pair<SUnit *, int>> Queue;

        Queue.push_back({TDM, 0});
        Visited.insert(TDM);

        unsigned Head = 0;
        while (Head < Queue.size()) {
          auto [Curr, Dist] = Queue[Head++];

          if (Dist >= MaxDepth) continue;

          for (const SDep &Pred : Curr->Preds) {
            SUnit *PredSU = Pred.getSUnit();
            if (PredSU->isBoundaryNode()) continue;
            if (Visited.count(PredSU)) continue;

            float Score = BaseBonus / (float)(Dist + 1);
            TDMReachability[PredSU] += Score;

            Visited.insert(PredSU);
            Queue.push_back({PredSU, Dist + 1});
          }
        }
      }
    };

    ComputeTDMReachability();

    LLVM_DEBUG(dbgs() << "GCNAttention: TDM Pattern Detected! Occupancy: "
                      << CurrentOccupancy << ", Target Cycles: " << CycleTarget << "\n");

    // Compute dynamic height scaling
    unsigned MaxHeight = 0;
    for (SUnit &SU : DAG->SUnits) {
      if (SU.getHeight() > MaxHeight)
        MaxHeight = SU.getHeight();
    }
    // Target max height score contribution ~2000
    // Ensure we don't divide by zero
    dbgs() << "GCNAttention: MaxHeight=" << MaxHeight << "\n";
    dbgs() << "GCNAttention: ScaleFactor=" << 2000.0f / (float)(MaxHeight + 1) << "\n";
    HeightScaleFactor = 2000.0f / (float)(MaxHeight + 1);
    LLVM_DEBUG(dbgs() << "GCNAttention: MaxHeight=" << MaxHeight
                      << ", ScaleFactor=" << HeightScaleFactor << "\n");
  }
}

SUnit *GCNAttentionSchedStrategy::pickNode(bool &IsTopNode) {
  if (!CollectedUse)
    collectUse();

  if (!IsTDMLoop) {
    return AMDGPUMLSchedStrategy::pickNode(IsTopNode);
  }

  if (Top.Available.empty()) {
    return AMDGPUMLSchedStrategy::pickNode(IsTopNode);
  }
  IsTopNode = true;

  SUnit *BestSU = nullptr;
  int BestScore = INT_MIN;

  SUnit *FallbackSU = nullptr;
  int FallbackScore = INT_MIN;

  bool FoundDSRead = false;
  LLVM_DEBUG( {
    for (SUnit *SU : Top.Available) {
      // dbgs() << "GCNAttention: Available SU:" << SU->NodeNum << " " << *SU->getInstr();
      auto Class = classifySUnit(SU);
      if (Class == AttentionNodeClass::DS_LOAD)
        FoundDSRead = true;
    }
  });
  if (FoundDSRead) {
    LLVM_DEBUG(dbgs() << "GCNAttention: Found DS_READ in Top.Available\n");
  }

  unsigned CurrCycle = Top.getCurrCycle();

  for (SUnit *SU : Top.Available) {

    LLVM_DEBUG(dbgs() << "GCNAttention: Evaluating SU:" << SU->NodeNum << " " << *SU->getInstr() << "\n");

    if (FoundDSRead && (SU->NodeNum == 73 || SU->NodeNum == 74 || SU->NodeNum == 275 || SU->NodeNum == 276)) {
      LLVM_DEBUG(dbgs() << "GCNAttention: Evaluating SU:" << SU->NodeNum << " " << *SU->getInstr() << "\n");
      LLVM_DEBUG(dbgs() << "Succs: " << SU->Succs.size() << "\n");
      auto PredScore = getPredecessorScore(SU);
      LLVM_DEBUG(dbgs() << "PredScore: " << PredScore << "\n");
    }
    int Score = computeScore(SU, CurrCycle);
    bool IsValid = isValidCandidate(SU, &Top);

    if (IsValid) {
      if (Score > BestScore ||
          (Score == BestScore && BestSU && SU->NodeNum < BestSU->NodeNum)) {
        BestScore = Score;
        BestSU = SU;
      }
    } else {
      if (Score > FallbackScore ||
          (Score == FallbackScore && FallbackSU && SU->NodeNum < FallbackSU->NodeNum)) {
        FallbackScore = Score;
        FallbackSU = SU;
      }
    }
  }

  if (BestSU) {
    Top.removeReady(BestSU);
    if (BestSU->isBottomReady())
      Bot.removeReady(BestSU);
    LLVM_DEBUG(dbgs() << "GCNAttention: Picking BestSU(" << BestSU->NodeNum << ") Score=" << BestScore << " " << *BestSU->getInstr() << "\n");
    return BestSU;
  }

  if (FallbackSU) {
    Top.removeReady(FallbackSU);
    if (FallbackSU->isBottomReady())
      Bot.removeReady(FallbackSU);
    LLVM_DEBUG(dbgs() << "GCNAttention: Warning - Forced to pick RP-violating node SU("
                      << FallbackSU->NodeNum << ") Score=" << FallbackScore << "\n");
    return FallbackSU;
  }

  llvm_unreachable("No valid SUnit found in Top");
}

void GCNAttentionSchedStrategy::schedNode(SUnit *SU, bool IsTopNode) {
  if (IsTDMLoop && SU->isInstr()) {
    ScheduledInstructions.push_back(SU);
    auto Class = classifySUnit(SU);
    ScheduledClasses.push_back(Class);

    if (Class == AttentionNodeClass::DS_LOAD) {
      UnwaitedDSReads.push_back(SU);
    } else if (Class == AttentionNodeClass::WMMA) {
      // Find the latest DS_READ used by this WMMA
      int MaxIndex = -1;
      for (auto &Pred : SU->Preds) {
        SUnit *PredSU = Pred.getSUnit();
        for (int I = 0; I < (int)UnwaitedDSReads.size(); ++I) {
          if (UnwaitedDSReads[I] == PredSU) {
            if (I > MaxIndex) MaxIndex = I;
            break;
          }
        }
      }

      if (MaxIndex != -1) {
        // Remove the latest used DS_READ and all preceding it (they are now 'waited')
        UnwaitedDSReads.erase(UnwaitedDSReads.begin(), UnwaitedDSReads.begin() + MaxIndex + 1);
        // Indices shifted, invalidate cache
        WaitCntScoreCache.clear();
      }
    }
  }

  AMDGPUMLSchedStrategy::schedNode(SU, IsTopNode);
}

bool GCNAttentionSchedStrategy::detectTDMPattern(ScheduleDAGMI *DAG) {
  int TdmCount = 0, WmmaCount = 0, DsLoadCount = 0;
  const SIInstrInfo *TII = static_cast<const SIInstrInfo *>(DAG->TII);

  TDMInstructions.clear();
  WMMAInstructions.clear();

  for (SUnit &SU : DAG->SUnits) {
    if (!SU.isInstr()) continue;
    const MachineInstr *MI = SU.getInstr();
    unsigned Opc = MI->getOpcode();

    if (isTDMInstruction(Opc)) {
      TdmCount++;
      TDMInstructions.insert(&SU);
    }

    if (TII->isWMMA(*MI) || TII->isSWMMAC(*MI)) {
      WmmaCount++;
      WMMAInstructions.insert(&SU);
    }

    if (TII->isDS(*MI) && MI->mayLoad()) {
      DsLoadCount++;
    }
  }

  bool IsDetected = (TdmCount > 0 || WmmaCount > 0);

  if (IsDetected) {
    LLVM_DEBUG(dbgs() << "GCNAttention: Detected TDM loop with "
                      << TdmCount << " TDM, "
                      << WmmaCount << " WMMA, "
                      << DsLoadCount << " DS_LOAD instructions.\n");
  }

  return IsDetected;
}

unsigned GCNAttentionSchedStrategy::estimateOccupancy(ScheduleDAGMI *DAG, const GCNSubtarget &ST) {
  const SIMachineFunctionInfo *MFI = DAG->MF.getInfo<SIMachineFunctionInfo>();
  return MFI->getOccupancy();
}

unsigned GCNAttentionSchedStrategy::estimateTargetCycles(ScheduleDAGMI *DAG) {
  // TODO: Compute target cycles for panic mode detection based on
  // critical path length and resource constraints.
  return 0;
}

bool GCNAttentionSchedStrategy::isValidCandidate(SUnit *SU, SchedBoundary *Zone) {
  if (DAG->isTrackingPressure()) {
    const RegPressureTracker &RPTracker = Zone->isTop() ? DAG->getTopRPTracker() : DAG->getBotRPTracker();
    if (exceedsRegPressureLimit(SU, RPTracker))
      return false;
  }
  return true;
}

bool GCNAttentionSchedStrategy::exceedsRegPressureLimit(
    SUnit *SU, const RegPressureTracker &RPTracker) {

  PressureDiff &PDiff = DAG->getPressureDiff(SU);
  const SIRegisterInfo *SRI = static_cast<const SIRegisterInfo *>(DAG->MF.getSubtarget().getRegisterInfo());
  unsigned VGPRCriticalLimit = SRI->getRegPressureSetLimit(DAG->MF, AMDGPU::RegisterPressureSets::VGPR_32);
  unsigned SGPRCriticalLimit = SRI->getRegPressureSetLimit(DAG->MF, AMDGPU::RegisterPressureSets::SReg_32);

  for (const auto &P : PDiff) {
    if (!P.isValid())
      continue;
    unsigned PSetID = P.getPSet();
    int Delta = P.getUnitInc();

    unsigned CurrentPressure = RPTracker.getRegSetPressureAtPos()[PSetID];
    unsigned NewPressure = (int)CurrentPressure + Delta > 0 ? CurrentPressure + Delta : 0;

    if (PSetID == VGPRCriticalLimit && NewPressure > VGPRCriticalLimit)
      return true;
    if (PSetID == SGPRCriticalLimit && NewPressure > SGPRCriticalLimit)
      return true;
  }

  return false;
}

bool GCNAttentionSchedStrategy::canMaintainOccupancy(SUnit *SU) {
  // TODO: Check if scheduling SU would increase register pressure
  // beyond the threshold for current occupancy target.
  return true;
}

AttentionNodeClass GCNAttentionSchedStrategy::classifySUnit(SUnit *SU) {
  auto It = NodeClassCache.find(SU);
  if (It != NodeClassCache.end())
    return It->second;

  if (!SU->isInstr())
    return AttentionNodeClass::OTHER;

  const MachineInstr *MI = SU->getInstr();
  const SIInstrInfo *TII = static_cast<const SIInstrInfo *>(DAG->TII);
  unsigned Opc = MI->getOpcode();

  AttentionNodeClass Class;

  // TODO: Better way of doing this?
  if (TDMInstructions.contains(SU)) {
    Class = AttentionNodeClass::TDM;
  }
  else if (WMMAInstructions.contains(SU) || TII->isSWMMAC(*MI)) {
    Class = AttentionNodeClass::WMMA;
  }
  else if (Opc == AMDGPU::DS_SWIZZLE_B32 ||
           Opc == AMDGPU::DS_PERMUTE_B32 ||
           Opc == AMDGPU::DS_BPERMUTE_B32) {
    Class = AttentionNodeClass::VALU;
  }
  // Real DS memory loads (must check AFTER swizzle/permute check)
  else if (TII->isDS(*MI) && MI->mayLoad()) {
    Class = AttentionNodeClass::DS_LOAD;
  }
  else if (TII->isVALU(*MI) || TII->isFLAT(*MI) || TII->isMUBUF(*MI) ||
           TII->isMTBUF(*MI) || TII->isMIMG(*MI)) {
    Class = AttentionNodeClass::VALU;
  }
  else if (TII->isSALU(*MI) || TII->isSMRD(*MI) || TII->isSOP1(*MI) ||
           TII->isSOP2(*MI) || TII->isSOPC(*MI) || TII->isSOPK(*MI) ||
           TII->isSOPP(*MI)) {
    Class = AttentionNodeClass::SALU;
  }
  else {
    Class = AttentionNodeClass::OTHER;
    if (!MI->isCopy() && !MI->isDebugInstr() && !MI->isLabel() && !MI->isTerminator()) {
      dbgs() << "GCNAttention: Unclassified Instruction SU("
             << SU->NodeNum << ") Op=" << *MI << "\n";
      llvm_unreachable("Unclassified instruction in Attention Scheduler");
    }
  }

  NodeClassCache[SU] = Class;
  return Class;
}

int GCNAttentionSchedStrategy::computeScore(SUnit *SU, unsigned CurrCycle) {
  int NodeScore = getNodeClassScore(SU);
  int HeightScore = getHeightScore(SU);
  int BurstScore = getBurstControlScore(SU);
  int HazardScore = getHazardScore(SU, CurrCycle);
  int PredScore = getPredecessorScore(SU);
  int AffinityScore = getSuccessorAffinityScore(SU);
  int WaitScore = getWaitCntScore(SU);
  int CoExecScore = getCoExecScore(SU);
  // TODO: Do ideal ratio like done in base (based on HWUI)

  int Score = NodeScore + HeightScore + BurstScore + HazardScore
            + PredScore + AffinityScore + WaitScore + CoExecScore;

  LLVM_DEBUG(dbgs() << "    SU(" << SU->NodeNum << ") Score=" << Score
                    << " [Class=" << NodeScore
                    << ", Height=" << HeightScore
                    << ", Burst=" << BurstScore
                    << ", Hazard=" << HazardScore
                    << ", Pred=" << PredScore
                    << ", Aff=" << AffinityScore
                    << ", Wait=" << WaitScore
                    << ", CoExec=" << CoExecScore << "]\n");

  return Score;
}

int GCNAttentionSchedStrategy::getNodeClassScore(SUnit *SU) {
  AttentionNodeClass Class = classifySUnit(SU);
  return Weights.NodeClassBase[static_cast<int>(Class)];
}

int GCNAttentionSchedStrategy::getHeightScore(SUnit *SU) {
  float multiplier = PanicMode ? (HeightScaleFactor * 2.0f)
                               : HeightScaleFactor;
  return (int)(SU->getHeight() * multiplier);
}

int GCNAttentionSchedStrategy::getBurstControlScore(SUnit *SU) {
  AttentionNodeClass CurrClass = classifySUnit(SU);

  // TODO: extend to other cases as needed
  if (CurrClass != AttentionNodeClass::DS_LOAD)
    return 0;

  unsigned BufferSize = UnwaitedDSReads.size();

  if (BufferSize > 10) {
    return -15000;
  } else if (BufferSize > 4) {
    return -1500 * (BufferSize - 4);
  } else {
    return 200;
  }
}

int GCNAttentionSchedStrategy::getHazardScore(SUnit *SU, unsigned CurrCycle) {
  unsigned StallCycles = getLatencyStallCycles(SU, CurrCycle);

  AttentionNodeClass Class = classifySUnit(SU);
  LLVM_DEBUG({
    if (Class == AttentionNodeClass::WMMA) {
      dbgs() << "    WMMA SU(" << SU->NodeNum << ") TopReadyCycle="
             << SU->TopReadyCycle << ", CurrCycle=" << CurrCycle
             << ", BaseStall=" << StallCycles << "\n";
    }
  });

  if (StallCycles > 0) {
    LLVM_DEBUG(dbgs() << "GCNAttention: Detected Hazard Stall " << StallCycles
                      << " for SU(" << SU->NodeNum << ") at Cycle " << CurrCycle << "\n");
    return Weights.HazardPenalty * StallCycles;
  }

  return 0;
}

int GCNAttentionSchedStrategy::getPredecessorScore(SUnit *SU) {
  int bonus = 0;
  int TDMReachBonus = 0;
  int ImmediateBonus = 0;

  auto It = TDMReachability.find(SU);
  if (It != TDMReachability.end()) {
    TDMReachBonus = (int)It->second;
    bonus += TDMReachBonus;
  }

  for (auto &Succ : SU->Succs) {
    SUnit *SuccSU = Succ.getSUnit();
    if (!SuccSU) continue;

    AttentionNodeClass SuccClass = classifySUnit(SuccSU);
    int LocalBonus = 0;

    if (SuccClass == AttentionNodeClass::TDM || SuccClass == AttentionNodeClass::WMMA) {
      unsigned PredsLeft = SuccSU->NumPredsLeft;
      // If this is the last predecessor, we are "Unlocking" the node -> Big Bonus
      if (PredsLeft == 1) {
        LocalBonus = 10000;
      } else if (PredsLeft > 1) {
        // Prioritize nodes that are closer to unlocking (fewer preds left)
        // and ensure we work towards pending critical nodes.
        int BaseBonus = Weights.PredecessorBonusPending;

        // TODO: Ideally compute from resource ratio like base scheduler
        if (UnwaitedDSReads.size() > 4)
           BaseBonus /= 2;
        if (UnwaitedDSReads.size() > 8)
           BaseBonus = -10000; // Strong penalty to stop new chains

        LocalBonus = BaseBonus + (2000 / PredsLeft);
      }
    }
    ImmediateBonus = std::max(ImmediateBonus, LocalBonus);
  }

  bonus += ImmediateBonus;

  if (bonus > 0) {
    LLVM_DEBUG(dbgs() << "      PredBonus SU(" << SU->NodeNum << "): Reach=" << TDMReachBonus
                      << ", Immediate=" << ImmediateBonus << "\n");
  }

  return bonus;
}

int GCNAttentionSchedStrategy::getSuccessorAffinityScore(SUnit *SU) {
  if (ScheduledInstructions.empty()) return 0;
  SUnit *LastScheduledSU = ScheduledInstructions.back();

  for (auto &Succ : SU->Succs) {
    SUnit *SuccSU = Succ.getSUnit();
    if (!SuccSU) continue;

    AttentionNodeClass LastClass = ScheduledClasses.back();
    AttentionNodeClass CurrentClass = classifySUnit(SU);

    for (auto &LastSucc : LastScheduledSU->Succs) {
      if (SuccSU == LastSucc.getSUnit()) {
        AttentionNodeClass SuccClass = classifySUnit(SuccSU);
        // Special Case D: DS_READ -> DS_READ feeding same WMMA
        if (LastClass == AttentionNodeClass::DS_LOAD &&
            CurrentClass == AttentionNodeClass::DS_LOAD &&
            SuccClass == AttentionNodeClass::WMMA) {
              return Weights.AffinityBonus;
        }
      }
    }
  }
  return 0;
}

int GCNAttentionSchedStrategy::getWaitCntScore(SUnit *SU) {
  if (UnwaitedDSReads.empty()) return 0;
  if (classifySUnit(SU) != AttentionNodeClass::WMMA) return 0;

  auto It = WaitCntScoreCache.find(SU);
  if (It != WaitCntScoreCache.end())
    return It->second;

  int MaxIndex = -1;
  for (auto &Pred : SU->Preds) {
    SUnit *PredSU = Pred.getSUnit();
    for (int I = 0; I < (int)UnwaitedDSReads.size(); ++I) {
      if (UnwaitedDSReads[I] == PredSU) {
        if (I > MaxIndex) MaxIndex = I;
        break;
      }
    }
  }

  int Score = 0;
  if (MaxIndex != -1) {
    Score = -MaxIndex * 500;
  }

  WaitCntScoreCache[SU] = Score;
  return Score;
}

unsigned GCNAttentionSchedStrategy::getCoExecWindowRemaining() const {
  // Tracked in base class.
  if (SchedMFMA.empty())
    return 0;

  SUnit *LastWMMA = SchedMFMA.back();
  unsigned WMMAIssueCycle = LastWMMA->TopReadyCycle;
  unsigned WMMALatency = LastWMMA->Latency;  // Should be ~8/16 for WMMA
  unsigned WindowEnd = WMMAIssueCycle + WMMALatency;
  unsigned CurrCycle = Top.getCurrCycle();

  if (CurrCycle < WindowEnd)
    return WindowEnd - CurrCycle;

  return 0;
}

int GCNAttentionSchedStrategy::getCoExecScore(SUnit *SU) {
  unsigned WindowRemaining = getCoExecWindowRemaining();

  if (WindowRemaining == 0)
    return 0;

  AttentionNodeClass Class = classifySUnit(SU);
  int Score = 0;

  switch (Class) {
    case AttentionNodeClass::WMMA:
      // Penalize WMMA during co-exec window (would stall)
      // Penalty proportional to remaining window cycles
      Score = OptCoExecWMMAStallPenalty * WindowRemaining;
      break;

    // TODO: For the following, we need to be aware of the interleave pipe and what you can issue.
    // FIXME
    case AttentionNodeClass::DS_LOAD:
      // Bonus for DS_LOAD - can fill co-exec slot
      Score = OptCoExecDSLoadBonus;
      break;

    case AttentionNodeClass::VALU:
      // Bonus for VALU - can fill co-exec slot
      Score = OptCoExecVALUBonus;
      break;

    case AttentionNodeClass::SALU:
      // Small bonus for SALU
      Score = 500;
      break;

    default:
      Score = 0;
      break;
  }

  if (Score != 0) {
    LLVM_DEBUG(dbgs() << "    CoExec: Window=" << WindowRemaining
                      << " cycles, Score=" << Score << "\n");
  }

  return Score;
}

// Mutation to fix TDM latency
class TDMLatencyMutation : public ScheduleDAGMutation {
public:
  void apply(ScheduleDAGInstrs *DAG) override {
    for (SUnit &SU : DAG->SUnits) {
      if (!SU.isInstr()) continue;

      unsigned Opc = SU.getInstr()->getOpcode();
      bool IsTDM = isTDMInstruction(Opc);

      if (!IsTDM) continue;

      // Check successors for other TDM instructions
      for (SDep &Succ : SU.Succs) {
        if (Succ.getKind() != SDep::Data) continue;

        SUnit *SuccSU = Succ.getSUnit();
        if (!SuccSU->isInstr()) continue;

        unsigned SuccOpc = SuccSU->getInstr()->getOpcode();
        bool SuccIsTDM = isTDMInstruction(SuccOpc);

        if (SuccIsTDM) {
          Succ.setLatency(4); // Set to small latency (4 cycles)
          errs() << "TDMLatencyMutation: Set TDM->TDM latency to 4 for SU("
                            << SU.NodeNum << ") -> SU(" << SuccSU->NodeNum << ")\n";
        }
      }
    }
  }
};

std::unique_ptr<ScheduleDAGMutation> llvm::createTDMLatencyDAGMutation() {
  return std::make_unique<TDMLatencyMutation>();
}
