#!/usr/bin/env python3
"""
CEMU — Divergence Demo

Demonstrates warp divergence behavior with if/else branches.
4 scenarios: no divergence, even/odd, nested, multi-way.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Cemu import CUDASimulator


def PrintHeader(Title):
    Line = "=" * 60
    print(f"\n{Line}")
    print(f"  {Title}")
    print(Line)


def RunAndVerify(Name, Kernel, Grid, Block, Args, Verifier):
    Sim = CUDASimulator()
    for Buf in Args:
        if hasattr(Buf, '_Data') and not hasattr(Buf, '_Verified'):
            pass
    Sim.Launch(Kernel, Grid=Grid, Block=Block, Args=Args)
    Report = Sim.Run(Deterministic=True)
    Correct = Verifier(Args)
    Status = "PASS" if Correct else "FAIL"
    print(f"  [{Status}] {Name}")
    print(f"  DivergenceRate: {Report.DivergenceRate:.4f}")
    print(f"  TotalAccesses:  {Report.TotalMemoryAccesses}")
    return Correct


# =========================================================================
# 1. No Divergence
# =========================================================================
def TestNoDivergence():
    PrintHeader("1. No Divergence — all threads take same branch")

    Data = CUDASimulator().Malloc(64, 'float32')

    def Kernel(Ctx, Data):
        if Ctx.ThreadIdxX < 64:
            Data[Ctx.GlobalThreadIndex] = 42.0

    def Verify(Args):
        D = Args[0]
        for i in range(64):
            if D.GetItem(i) != 42.0:
                return False
        return True

    return RunAndVerify("NoDivergence", Kernel, (1,), (64,), (Data,), Verify)


# =========================================================================
# 2. Even/Odd Divergence
# =========================================================================
def TestEvenOdd():
    PrintHeader("2. Even/Odd — full warp divergence")

    Data = CUDASimulator().Malloc(64, 'float32')

    def Kernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        if Ctx.ThreadIdxX % 2 == 0:
            Data[GId] = 1.0
        else:
            Data[GId] = 999.0

    def Verify(Args):
        D = Args[0]
        for i in range(64):
            Expected = 1.0 if i % 2 == 0 else 999.0
            if D.GetItem(i) != Expected:
                print(f"    Mismatch at [{i}]: got {D.GetItem(i)}, expected {Expected}")
                return False
        return True

    return RunAndVerify("EvenOdd", Kernel, (1,), (64,), (Data,), Verify)


# =========================================================================
# 3. Nested Branches
# =========================================================================
def TestNested():
    PrintHeader("3. Nested — 2-level nested if/else")

    Data = CUDASimulator().Malloc(64, 'float32')

    def Kernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        if Ctx.ThreadIdxX % 4 == 0:
            if Ctx.ThreadIdxX % 8 == 0:
                Data[GId] = 3.0
            else:
                Data[GId] = 2.0
        else:
            Data[GId] = 1.0

    def Verify(Args):
        D = Args[0]
        for i in range(64):
            if i % 8 == 0:
                Expected = 3.0
            elif i % 4 == 0:
                Expected = 2.0
            else:
                Expected = 1.0
            if D.GetItem(i) != Expected:
                print(f"    Mismatch at [{i}]: got {D.GetItem(i)}, expected {Expected}")
                return False
        return True

    return RunAndVerify("Nested", Kernel, (1,), (64,), (Data,), Verify)


# =========================================================================
# 4. Multi-way If/Else Chain
# =========================================================================
def TestIfElseChain():
    PrintHeader("4. IfElseChain — 3-way branch, spans 2 warps")

    Data = CUDASimulator().Malloc(64, 'float32')

    def Kernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        T = Ctx.ThreadIdxX
        if T < 16:
            Data[GId] = 10.0
        elif T < 48:
            Data[GId] = 20.0
        else:
            Data[GId] = 30.0

    def Verify(Args):
        D = Args[0]
        for i in range(64):
            if i < 16:
                Expected = 10.0
            elif i < 48:
                Expected = 20.0
            else:
                Expected = 30.0
            if D.GetItem(i) != Expected:
                print(f"    Mismatch at [{i}]: got {D.GetItem(i)}, expected {Expected}")
                return False
        return True

    return RunAndVerify("IfElseChain", Kernel, (1,), (64,), (Data,), Verify)


# =========================================================================
# Main
# =========================================================================
if __name__ == '__main__':
    print()
    print("  CEMU — Warp Divergence Demo")
    print("  ==========================")

    Tests = [
        ("NoDivergence",   TestNoDivergence),
        ("EvenOdd",        TestEvenOdd),
        ("Nested",         TestNested),
        ("IfElseChain",    TestIfElseChain),
    ]

    Results = {}
    for Name, Func in Tests:
        try:
            Results[Name] = Func()
        except Exception as e:
            print(f"  EXCEPTION: {e}")
            import traceback
            traceback.print_exc()
            Results[Name] = False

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
    print("  All tests passed!" if AllPass else "  Some tests failed.")
    print()
