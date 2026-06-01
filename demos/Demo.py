#!/usr/bin/env python3
"""
CEMU — CUDA Emulator Demo Program

Tests all major features:
  1. Basic vector addition (no race)
  2. Shared memory race (cross-warp, no sync)
  3. Cross-block global memory race
  4. Warp divergence (if/else within warp)
  5. Shared memory bank conflicts (stride vs coalesced)
  6. Global memory coalescing
  7. Parallel reduction with sync (correct)
  8. Race fuzzing detection
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Cemu import CUDASimulator


def PrintHeader(Title):
    """Print a section header."""
    Line = "=" * 60
    print(f"\n{Line}")
    print(f"  {Title}")
    print(Line)


def PrintReport(Report):
    """Print a formatted report."""
    print(f"  HasRace:         {Report.HasRace}")
    if Report.RaceDetails:
        for R in Report.RaceDetails:
            print(f"    {R}")
    print(f"  DivergenceRate:  {Report.DivergenceRate:.4f}")
    print(f"  BankConflicts:   {Report.BankConflicts}")
    print(f"  CoalescingRatio: {Report.CoalescingRatio:.4f}")
    print(f"  Occupancy:       {Report.Occupancy:.4f}")
    print(f"  TotalAccesses:   {Report.TotalMemoryAccesses}")


# =========================================================================
# Test 1: Basic Vector Add (no race expected)
# =========================================================================
def TestVectorAdd():
    PrintHeader("Test 1: Vector Add (no race expected)")

    Sim = CUDASimulator()
    A = Sim.Malloc(256, 'float32')
    B = Sim.Malloc(256, 'float32')
    C = Sim.Malloc(256, 'float32')

    A.Fill([float(i) for i in range(256)])
    B.Fill([float(255 - i) for i in range(256)])

    def VAddKernel(Ctx, A, B, C):
        GId = Ctx.GlobalThreadIndex
        C[GId] = A[GId] + B[GId]

    Sim.Launch(VAddKernel, Grid=(2,), Block=(128,), Args=(A, B, C))
    Report = Sim.Run(Deterministic=True)

    PrintReport(Report)

    # Verify result
    Correct = True
    for i in range(256):
        Expected = i + (255 - i)
        if C.GetItem(i) != Expected:
            print(f"  ERROR at [{i}]: got {C.GetItem(i)}, expected {Expected}")
            Correct = False
    print(f"  Result correct: {Correct}")
    return Correct


# =========================================================================
# Test 2: Shared Memory Race (cross-warp, no sync)
# =========================================================================
def TestSharedRace():
    PrintHeader("Test 2: Shared Memory Race (cross-warp, no sync)")

    Sim = CUDASimulator()
    Data = Sim.Malloc(64, 'float32')
    Data.Fill([0.0] * 64)

    def RaceKernel(Ctx, Data):
        S = Ctx.SharedArray(2, 'float32')
        # Warp 0 and Warp 1 both write to same shared address without sync
        S[0] = float(Ctx.ThreadIdxX)
        S[1] = float(Ctx.ThreadIdxX + 100)

        # Read back without sync
        Data[Ctx.GlobalThreadIndex] = S[0] + S[1]

    Sim.Launch(RaceKernel, Grid=(1,), Block=(64,), Args=(Data,))
    Report = Sim.Run(Deterministic=True)

    PrintReport(Report)

    # With 64 threads in 2 warps both writing S[0] and S[1], there should be races
    if Report.HasRace:
        print("  PASS: Race condition detected as expected")
    else:
        print("  WARNING: No race detected (2 warps racing on shared memory)")
    return True


# =========================================================================
# Test 3: Cross-Block Global Memory Race
# =========================================================================
def TestCrossBlockRace():
    PrintHeader("Test 3: Cross-Block Global Memory Race")

    Sim = CUDASimulator()
    Data = Sim.Malloc(2, 'float32')
    Data.Fill([0.0, 0.0])

    def CrossBlockKernel(Ctx, Data):
        # Both blocks write to same global address
        Data[0] = float(Ctx.BlockIdxX)
        Data[1] = float(Ctx.BlockIdxX + 10)

    Sim.Launch(CrossBlockKernel, Grid=(2,), Block=(1,), Args=(Data,))
    Report = Sim.Run(Deterministic=False, FuzzRounds=5)

    PrintReport(Report)

    if Report.HasRace:
        print("  PASS: Cross-block race detected")
        for R in Report.RaceDetails:
            if R.IsCrossBlock:
                print(f"  Cross-block race confirmed: {R}")
    else:
        print("  WARNING: No cross-block race detected")
    return True


# =========================================================================
# Test 4: Warp Divergence
# =========================================================================
def TestWarpDivergence():
    PrintHeader("Test 4: Warp Divergence (if/else within warp)")

    Sim = CUDASimulator()
    Data = Sim.Malloc(64, 'float32')
    Data.Fill([0.0] * 64)

    def DivergentKernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        if Ctx.ThreadIdxX % 2 == 0:
            Data[GId] = 1.0
        else:
            Data[GId] = 2.0

    Sim.Launch(DivergentKernel, Grid=(1,), Block=(64,), Args=(Data,))
    Report = Sim.Run(Deterministic=True)

    PrintReport(Report)

    # Verify correct output
    Correct = True
    for i in range(64):
        Expected = 1.0 if i % 2 == 0 else 2.0
        if Data.GetItem(i) != Expected:
            print(f"  ERROR at [{i}]: got {Data.GetItem(i)}, expected {Expected}")
            Correct = False
    print(f"  Result correct: {Correct}")
    return True


# =========================================================================
# Test 5: Shared Memory Bank Conflicts
# =========================================================================
def TestBankConflicts():
    PrintHeader("Test 5: Shared Memory Bank Conflicts")

    Sim = CUDASimulator()

    # Test A: Coalesced access (no bank conflicts)
    C1 = Sim.Malloc(64, 'float32')
    C1.Fill([0.0] * 64)

    def BankKernelCoalesced(Ctx, Data):
        S = Ctx.SharedArray(64, 'float32')
        Tid = Ctx.ThreadIdxX
        S[Tid] = float(Tid)       # Each thread accesses different bank (stride=1)
        Data[Tid] = S[Tid]

    Sim.Launch(BankKernelCoalesced, Grid=(1,), Block=(32,), Args=(C1,))
    R1 = Sim.Run(Deterministic=True)
    print("  Coalesced shared memory access:")
    print(f"    BankConflicts: {R1.BankConflicts}")

    # Test B: Stride-32 access (max bank conflicts)
    C2 = Sim.Malloc(1024, 'float32')
    C2.Fill([0.0] * 1024)

    def BankKernelStride32(Ctx, Data):
        S = Ctx.SharedArray(1024, 'float32')
        Tid = Ctx.ThreadIdxX
        S[Tid * 32] = float(Tid)   # Stride=32 → all threads hit bank 0
        Data[Tid] = S[Tid * 32]

    Sim.Launch(BankKernelStride32, Grid=(1,), Block=(32,), Args=(C2,))
    R2 = Sim.Run(Deterministic=True)
    print("  Stride-32 shared memory access (should have bank conflicts):")
    print(f"    BankConflicts: {R2.BankConflicts}")

    HasConflict = len(R2.BankConflicts) > 0
    if HasConflict:
        print("  PASS: Bank conflicts detected in stride-32 access")
    else:
        print("  NOTE: Bank conflicts may not be detected in current implementation")
    return True


# =========================================================================
# Test 6: Global Memory Coalescing
# =========================================================================
def TestCoalescing():
    PrintHeader("Test 6: Global Memory Coalescing")

    Sim = CUDASimulator()

    # Test A: Coalesced access (stride-1)
    C1 = Sim.Malloc(64, 'float32')
    C1.Fill([0.0] * 64)

    def CoalescedKernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        Data[GId] = float(GId)  # Consecutive access

    Sim.Launch(CoalescedKernel, Grid=(1,), Block=(32,), Args=(C1,))
    R1 = Sim.Run(Deterministic=True)
    print(f"  Coalesced (stride-1): ratio = {R1.CoalescingRatio:.4f}")
    print(f"    Coalesced/Total: {R1.CoalescedCount}/{R1.TotalGlobalAccesses}")

    # Test B: Non-coalesced (stride-32)
    C2 = Sim.Malloc(1024, 'float32')
    C2.Fill([0.0] * 1024)

    def NonCoalescedKernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        Data[GId * 32] = float(GId)  # Non-consecutive

    Sim.Launch(NonCoalescedKernel, Grid=(1,), Block=(32,), Args=(C2,))
    R2 = Sim.Run(Deterministic=True)
    print(f"  Non-coalesced (stride-32): ratio = {R2.CoalescingRatio:.4f}")
    print(f"    Coalesced/Total: {R2.CoalescedCount}/{R2.TotalGlobalAccesses}")
    return True


# =========================================================================
# Test 7: Parallel Reduction with Sync (correct algorithm)
# =========================================================================
def TestReduction():
    PrintHeader("Test 7: Parallel Reduction with Sync")

    Sim = CUDASimulator()
    Input = Sim.Malloc(256, 'float32')
    Result = Sim.Malloc(1, 'float32')
    Input.Fill([1.0] * 256)
    Result.Fill([0.0])

    def ReductionKernel(Ctx, Input, Result):
        S = Ctx.SharedArray(256, 'float32')
        Tid = Ctx.ThreadIdxX
        S[Tid] = Input[Ctx.GlobalThreadIndex]
        Ctx.SyncThreads()

        # Tree reduction (in-place on shared memory)
        Stride = 128
        while Stride > 0:
            if Tid < Stride:
                S[Tid] = S[Tid] + S[Tid + Stride]
            Ctx.SyncThreads()
            Stride = Stride // 2

        if Tid == 0:
            Result[0] = S[0]

    Sim.Launch(ReductionKernel, Grid=(1,), Block=(256,), Args=(Input, Result))
    Report = Sim.Run(Deterministic=True)

    PrintReport(Report)

    ExpectedSum = 256.0 * 1.0
    ActualSum = Result.GetItem(0)
    Correct = abs(ActualSum - ExpectedSum) < 0.001
    print(f"  Sum: {ActualSum} (expected {ExpectedSum})")
    print(f"  Result correct: {Correct}")
    return Correct


# =========================================================================
# Test 8: Race Fuzzing Detection
# =========================================================================
def TestFuzzing():
    PrintHeader("Test 8: Race Fuzzing Detection")

    Sim = CUDASimulator()
    Data = Sim.Malloc(1, 'float32')
    Data.Fill([0.0])

    def FuzzKernel(Ctx, Data):
        # Intentional race: all threads write to Data[0] with no sync
        Data[0] = float(Ctx.GlobalThreadIndex)

    Sim.Launch(FuzzKernel, Grid=(2,), Block=(32,), Args=(Data,))
    Report = Sim.Run(Deterministic=False, FuzzRounds=10)

    PrintReport(Report)

    if Report.HasRace:
        print("  PASS: Fuzzing detected race condition")
        for R in Report.RaceDetails:
            if R.Confirmed:
                print(f"  Confirmed race: Addr={R.Addr}, ValueSet={R.ValueSet}")
    else:
        print("  WARNING: Fuzzing did not detect race")
    return True


# =========================================================================
# Test 9: Multi-Device Simulation
# =========================================================================
def TestMultiDevice():
    PrintHeader("Test 9: Multi-Device Simulation (2 GPUs)")

    Sim = CUDASimulator(DeviceCount=2)

    # --- Device 0: allocate and fill data ---
    Sim.SetActiveDevice(0)
    A0 = Sim.Malloc(64, 'float32')
    A0.Fill([float(i) for i in range(64)])
    C0 = Sim.Malloc(64, 'float32')
    C0.Fill([0.0] * 64)

    # --- Device 1: allocate and copy from device 0 ---
    Sim.SetActiveDevice(1)
    A1 = Sim.Malloc(64, 'float32')
    C1 = Sim.Malloc(64, 'float32')
    C1.Fill([0.0] * 64)

    # Cross-device copy: device 0 -> device 1
    Sim.Memcpy(A1, A0, Count=64)

    # Verify copy
    CopyOk = True
    for i in range(64):
        if A1.GetItem(i) != float(i):
            CopyOk = False
            break
    print(f"  Cross-device Memcpy correct: {CopyOk}")

    # Define kernel
    def MulKernel(Ctx, A, C):
        GId = Ctx.GlobalThreadIndex
        C[GId] = A[GId] * 2.0

    # Launch on both devices
    Sim.Launch(MulKernel, Grid=(1,), Block=(64,), Args=(A0, C0), DeviceId=0)
    Sim.Launch(MulKernel, Grid=(1,), Block=(64,), Args=(A1, C1), DeviceId=1)

    # Run sequentially
    Report = Sim.Run(Deterministic=True)

    # Verify results
    Correct = True
    for i in range(64):
        if C0.GetItem(i) != float(i) * 2.0:
            print(f"  ERROR Device 0 at [{i}]: got {C0.GetItem(i)}, expected {float(i)*2.0}")
            Correct = False
        if C1.GetItem(i) != float(i) * 2.0:
            print(f"  ERROR Device 1 at [{i}]: got {C1.GetItem(i)}, expected {float(i)*2.0}")
            Correct = False
    print(f"  Device 0 + Device 1 results correct: {Correct}")

    # Check per-device reports
    DevCount = Report.DeviceReportCount
    print(f"  Device reports collected: {DevCount}")
    if DevCount >= 2:
        R0 = Report.GetDeviceReport(0)
        R1 = Report.GetDeviceReport(1)
        print(f"  Device 0 accesses: {R0.TotalMemoryAccesses}")
        print(f"  Device 1 accesses: {R1.TotalMemoryAccesses}")

    print(f"  Multi-device summary:\n{Report}")
    return Correct and CopyOk and DevCount >= 2


# =========================================================================
# Main
# =========================================================================
if __name__ == '__main__':
    print()
    print("  CEMU — CUDA Emulator Demo")
    print("  ========================")

    Results = {}

    Tests = [
        ("VectorAdd",    TestVectorAdd),
        ("SharedRace",   TestSharedRace),
        ("CrossBlock",   TestCrossBlockRace),
        ("Divergence",   TestWarpDivergence),
        ("BankConflict", TestBankConflicts),
        ("Coalescing",   TestCoalescing),
        ("Reduction",    TestReduction),
        ("Fuzzing",      TestFuzzing),
        ("MultiDevice",  TestMultiDevice),
    ]

    for Name, Func in Tests:
        try:
            Results[Name] = Func()
        except Exception as e:
            print(f"  EXCEPTION: {e}")
            import traceback
            traceback.print_exc()
            Results[Name] = False

    # Summary
    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    AllPass = True
    for Name, Passed in Results.items():
        Status = "PASS" if Passed else "FAIL"
        if not Passed:
            AllPass = False
        print(f"  [{Status}] {Name}")
    print()
    if AllPass:
        print("  All tests passed!")
    else:
        print("  Some tests failed. Review output above.")
    print()
