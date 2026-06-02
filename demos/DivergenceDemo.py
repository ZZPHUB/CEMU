#!/usr/bin/env python3
# ============================================================
# CEMU — Warp Divergence Demo
# CEMU — Warp 发散演示
# ============================================================
# Demonstrates warp divergence behavior with if/else branches.
# 演示 if/else 分支导致的 Warp 发散行为。
#
# The Instrumenter injects _CemuBranchEnter() at each branch body,
# BranchRecords are collected, and the report computes divergence rate.
# Instrumenter 在每个分支体注入 _CemuBranchEnter()，
# BranchRecord 被收集，报告计算发散率。
#
# 4 scenarios / 4 个场景:
#   1. No divergence — all threads take the same path
#      无发散 — 所有线程走相同路径
#   2. Even/Odd — full warp divergence on ThreadIdx % 2
#      完全发散 — 根据 ThreadIdx % 2 分支
#   3. Nested — 2-level nested if/else
#      嵌套 — 两层嵌套 if/else
#   4. IfElseChain — 3-way elif chain spanning 2 warps
#      多路分支 — 3 路 elif 链，跨越 2 个 Warp

import os

# 模块从 .venv 的安装包中导入
# Modules are imported from the .venv installed package
from Cemu import CUDASimulator


def PrintHeader(Title):
    """打印带分隔线的标题 | Print section header"""
    Line = "=" * 60
    print(f"\n{Line}")
    print(f"  {Title}")
    print(Line)


def RunAndVerify(Name, Kernel, Grid, Block, Args, Verifier):
    """
    通用的运行+核验函数 | Generic run + verify function.
    
    :param Name:     测试名称 | Test name
    :param Kernel:   kernel 函数 | Kernel function
    :param Grid:     Grid 配置 | Grid config
    :param Block:    Block 配置 | Block config
    :param Args:     参数列表 | Arguments tuple
    :param Verifier: 核验函数，接收 Args，返回 bool | Verifier callback
    :return:         bool 测试是否通过 | Whether test passed
    """
    Sim = CUDASimulator()
    Sim.Launch(Kernel, Grid=Grid, Block=Block, Args=Args)
    Report = Sim.Run(Deterministic=True)  # 确定性模式执行 | Deterministic execution

    Correct = Verifier(Args)
    Status = "PASS" if Correct else "FAIL"
    print(f"  [{Status}] {Name}")
    # {:.4f} 格式化为 4 位小数 | Format as 4 decimal places
    print(f"  DivergenceRate: {Report.DivergenceRate:.4f}")
    print(f"  TotalAccesses:  {Report.TotalMemoryAccesses}")
    return Correct


# =========================================================================
# 1. No Divergence — all threads take the same branch
# 1. 无发散 — 所有线程走同一分支
# =========================================================================
# 条件 ThreadIdxX < 64 对 0-63 所有线程都成立，所以所有线程都走 if 路径。
# The condition ThreadIdxX < 64 is true for ALL threads (0-63),
# so ALL threads take the 'if' path → no divergence.
def TestNoDivergence():
    PrintHeader("1. No Divergence — all threads take same branch")

    Data = CUDASimulator().Malloc(64, 'float32')

    def Kernel(Ctx, Data):
        # 条件始终为真，所有线程走 if | Condition always true, all take if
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
# 2. Even/Odd — full warp divergence
# 2. 偶数/奇数 — 完全 Warp 发散
# =========================================================================
# ThreadIdx % 2 使 Warp 中一半线程走 if、一半走 else → 完全发散
# ThreadIdx % 2: half the warp takes if, half takes else → full divergence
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
# 3. Nested Branches — 2-level nested if/else
# 3. 嵌套分支 — 两层嵌套 if/else
# =========================================================================
# 外层 if/else 按 ThreadIdx % 4 分流，内层按 ThreadIdx % 8 再分流。
# Outer if/else branches on ThreadIdx % 4, inner on ThreadIdx % 8.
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
# 4. Multi-way If/Else Chain — 3-way branch, spans 2 warps
# 4. 多路分支 — 3 路 elif 链，跨越 2 个 Warp
# =========================================================================
# 64 线程跨越 2 个 Warp（Warp 0: T0-31, Warp 1: T32-63）。
# 三个分支：T<16, T<48, else。
# elif 在 AST 中是嵌套在 orelse 中的 If 节点，两个分支点都会被插桩。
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
            traceback.print_exc()  # 打印完整堆栈 | Print full stack trace
            Results[Name] = False

    # 汇总 | Summary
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
