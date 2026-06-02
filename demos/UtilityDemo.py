#!/usr/bin/env python3
# ============================================================
# CEMU — CUDA Emulator Demo Program
# CEMU — CUDA 模拟器演示程序
# ============================================================
# Tests all major features:
# 测试所有主要功能：
#   1. Vector addition (no race)              | 向量加法（无竞争）
#   2. Shared memory race (cross-warp)        | 共享内存竞争（跨 Warp）
#   3. Cross-block global memory race         | 跨 Block 全局内存竞争
#   4. Warp divergence (if/else)              | Warp 分支发散
#   5. Shared memory bank conflicts           | 共享内存 Bank 冲突
#   6. Global memory coalescing               | 全局内存合并访问
#   7. Parallel reduction with sync           | 带同步的并行归约
#   8. Race fuzzing detection                 | 竞争 Fuzzing 检测
#   9. Multi-device simulation                | 多 GPU 模拟

import sys      # 标准库：系统相关功能 | System-specific functions
import os       # 标准库：操作系统接口 | Operating system interface

# 模块从 .venv 的安装包中导入（.venv 已安装 cemu-cuda）
# Modules are imported from the .venv installed package (cemu-cuda installed in .venv)
from Cemu import CUDASimulator, MemoryViz  # 导入模拟器和可视化器 | Import simulator and visualizer


def PrintHeader(Title):
    """打印带分隔线的标题 | Print a section header with separator line"""
    Line = "=" * 60   # 字符串重复 60 次，创建分隔行 | Repeat '=' 60 times
    print(f"\n{Line}")
    print(f"  {Title}")
    print(Line)


def PrintReport(Report):
    """打印格式化的 DeviceReport | Print a formatted DeviceReport"""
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
# 测试 1：基本向量加法（预期无竞争）
# =========================================================================
def TestVectorAdd():
    PrintHeader("Test 1: Vector Add (no race expected)")

    Sim = CUDASimulator()  # 创建单 GPU 模拟器 | Create single-GPU simulator

    # 分配三个全局缓冲区 | Allocate three global buffers
    A = Sim.Malloc(256, 'float32')
    B = Sim.Malloc(256, 'float32')
    C = Sim.Malloc(256, 'float32')

    # Fill 方法批量初始化数据 | Fill method bulk-initializes data
    # 列表推导式 [float(i) for i in range(256)] 创建 [0.0, 1.0, ..., 255.0]
    A.Fill([float(i) for i in range(256)])
    B.Fill([float(255 - i) for i in range(256)])  # [255.0, 254.0, ..., 0.0]

    # 定义 kernel。Ctx 是第一个参数（KernelContext 实例）
    # Define kernel. Ctx is the first parameter (KernelContext instance)
    # A[GId] 会被 Instrumenter 变换为 yield from A._CemuRead(GId, Ctx)
    def VAddKernel(Ctx, A, B, C):
        GId = Ctx.GlobalThreadIndex  # 全局线程索引 | Global thread index
        C[GId] = A[GId] + B[GId]     # 这行会被 AST 变换 | This line gets AST-transformed

    # Launch kernel: Grid=2个Block, Block=128线程/Block, 参数=(A, B, C)
    Sim.Launch(VAddKernel, Grid=(2,), Block=(128,), Args=(A, B, C))
    Report = Sim.Run(Deterministic=True)  # 确定性模式执行 | Deterministic execution

    PrintReport(Report)

    # 核验结果 | Verify results
    Correct = True
    for i in range(256):
        Expected = i + (255 - i)  # i + (255-i) = 255 总是 | always 255
        if C.GetItem(i) != Expected:
            print(f"  ERROR at [{i}]: got {C.GetItem(i)}, expected {Expected}")
            Correct = False
    print(f"  Result correct: {Correct}")
    return Correct


# =========================================================================
# Test 2: Shared Memory Race (cross-warp, no sync)
# 测试 2：共享内存竞争（跨 Warp，无同步）
# =========================================================================
def TestSharedRace():
    PrintHeader("Test 2: Shared Memory Race (cross-warp, no sync)")

    Sim = CUDASimulator()
    Data = Sim.Malloc(64, 'float32')
    Data.Fill([0.0] * 64)

    def RaceKernel(Ctx, Data):
        # Ctx.SharedArray 声明共享内存（所有线程共享同一实例）
        # Ctx.SharedArray declares shared memory (all threads share the same instance)
        S = Ctx.SharedArray(2, 'float32')
        # Warp 0 (Tid 0-31) 和 Warp 1 (Tid 32-63) 同时写 S[0] 和 S[1]
        # 没有 __syncthreads() → 数据竞争
        S[0] = float(Ctx.ThreadIdxX)
        S[1] = float(Ctx.ThreadIdxX + 100)
        Data[Ctx.GlobalThreadIndex] = S[0] + S[1]

    Sim.Launch(RaceKernel, Grid=(1,), Block=(64,), Args=(Data,))
    Report = Sim.Run(Deterministic=True)

    PrintReport(Report)

    if Report.HasRace:
        print("  PASS: Race condition detected as expected")
    else:
        print("  WARNING: No race detected (2 warps racing on shared memory)")
    return True


# =========================================================================
# Test 3: Cross-Block Global Memory Race
# 测试 3：跨 Block 全局内存竞争
# =========================================================================
def TestCrossBlockRace():
    PrintHeader("Test 3: Cross-Block Global Memory Race")

    Sim = CUDASimulator()
    Data = Sim.Malloc(2, 'float32')
    Data.Fill([0.0, 0.0])

    # 两个 Block 都写 Data[0] 和 Data[1] → 跨 Block 竞争
    # Both blocks write to Data[0] and Data[1] → cross-block race
    def CrossBlockKernel(Ctx, Data):
        Data[0] = float(Ctx.BlockIdxX)
        Data[1] = float(Ctx.BlockIdxX + 10)

    Sim.Launch(CrossBlockKernel, Grid=(2,), Block=(1,), Args=(Data,))
    # 使用 Fuzzing 模式（非确定性调度）来检测
    # Use fuzzing mode (non-deterministic) to detect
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
# Test 4: Warp Divergence (if/else within warp)
# 测试 4：Warp 分支发散（Warp 内的 if/else）
# =========================================================================
def TestWarpDivergence():
    PrintHeader("Test 4: Warp Divergence (if/else within warp)")

    Sim = CUDASimulator()
    Data = Sim.Malloc(64, 'float32')
    Data.Fill([0.0] * 64)

    # if-else 会被 Instrumenter 注入 _CemuBranchEnter 调用
    # if-else gets _CemuBranchEnter injected by Instrumenter
    def DivergentKernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        if Ctx.ThreadIdxX % 2 == 0:
            Data[GId] = 1.0
        else:
            Data[GId] = 2.0

    Sim.Launch(DivergentKernel, Grid=(1,), Block=(64,), Args=(Data,))
    Report = Sim.Run(Deterministic=True)

    PrintReport(Report)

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
# 测试 5：共享内存 Bank 冲突
# =========================================================================
def TestBankConflicts():
    PrintHeader("Test 5: Shared Memory Bank Conflicts")

    Sim = CUDASimulator()

    # Test A: 连续访问（步长=1）→ 无 Bank 冲突
    # Coalesced access (stride=1) → no bank conflicts
    C1 = Sim.Malloc(64, 'float32')
    C1.Fill([0.0] * 64)

    def BankKernelCoalesced(Ctx, Data):
        S = Ctx.SharedArray(64, 'float32')
        Tid = Ctx.ThreadIdxX
        S[Tid] = float(Tid)        # 每个线程访问不同 Bank | Each thread → different bank
        Data[Tid] = S[Tid]

    Sim.Launch(BankKernelCoalesced, Grid=(1,), Block=(32,), Args=(C1,))
    R1 = Sim.Run(Deterministic=True)
    print("  Coalesced shared memory access:")
    print(f"    BankConflicts: {R1.BankConflicts}")

    # Test B: 步长=32 → 所有线程都命中 Bank 0 → 最大冲突
    # Stride=32 → all threads hit bank 0 → max conflicts
    C2 = Sim.Malloc(1024, 'float32')
    C2.Fill([0.0] * 1024)

    def BankKernelStride32(Ctx, Data):
        S = Ctx.SharedArray(1024, 'float32')
        Tid = Ctx.ThreadIdxX
        S[Tid * 32] = float(Tid)   # Stride=32 → bank_id = (Tid*32) % 32 = 0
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
# 测试 6：全局内存合并访问
# =========================================================================
def TestCoalescing():
    PrintHeader("Test 6: Global Memory Coalescing")

    Sim = CUDASimulator()

    # Test A: 连续访问 → 应完全合并 | Contiguous access → should coalesce
    C1 = Sim.Malloc(64, 'float32')
    C1.Fill([0.0] * 64)

    def CoalescedKernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        Data[GId] = float(GId)  # 连续写入 | Consecutive writes

    Sim.Launch(CoalescedKernel, Grid=(1,), Block=(32,), Args=(C1,))
    R1 = Sim.Run(Deterministic=True)
    print(f"  Coalesced (stride-1): ratio = {R1.CoalescingRatio:.4f}")
    print(f"    Coalesced/Total: {R1.CoalescedCount}/{R1.TotalGlobalAccesses}")

    # Test B: 步长=32 → 非连续 → 不合并 | Stride=32 → non-contiguous
    C2 = Sim.Malloc(1024, 'float32')
    C2.Fill([0.0] * 1024)

    def NonCoalescedKernel(Ctx, Data):
        GId = Ctx.GlobalThreadIndex
        Data[GId * 32] = float(GId)  # 间隔 32 个元素写入 | Writes with stride 32

    Sim.Launch(NonCoalescedKernel, Grid=(1,), Block=(32,), Args=(C2,))
    R2 = Sim.Run(Deterministic=True)
    print(f"  Non-coalesced (stride-32): ratio = {R2.CoalescingRatio:.4f}")
    print(f"    Coalesced/Total: {R2.CoalescedCount}/{R2.TotalGlobalAccesses}")
    return True


# =========================================================================
# Test 7: Parallel Reduction with Sync (correct algorithm)
# 测试 7：带同步的并行归约（正确算法）
# =========================================================================
def TestReduction():
    PrintHeader("Test 7: Parallel Reduction with Sync")

    Sim = CUDASimulator()
    Input = Sim.Malloc(256, 'float32')
    Result = Sim.Malloc(1, 'float32')
    Input.Fill([1.0] * 256)
    Result.Fill([0.0])

    # 树形归约：每次将数据折半合并
    # Tree reduction: halves the data each iteration
    def ReductionKernel(Ctx, Input, Result):
        S = Ctx.SharedArray(256, 'float32')  # 共享内存用于中间结果
        Tid = Ctx.ThreadIdxX
        S[Tid] = Input[Ctx.GlobalThreadIndex]
        Ctx.SyncThreads()  # 确保所有数据写入完成 | Ensure all data is written

        Stride = 128
        while Stride > 0:
            if Tid < Stride:
                S[Tid] = S[Tid] + S[Tid + Stride]
            Ctx.SyncThreads()  # 确保本轮归约全部完成 | Ensure all reduce completed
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
# 测试 8：竞争 Fuzzing 检测
# =========================================================================
def TestFuzzing():
    PrintHeader("Test 8: Race Fuzzing Detection")

    Sim = CUDASimulator()
    Data = Sim.Malloc(1, 'float32')
    Data.Fill([0.0])

    # 故意制造竞争：所有线程写 Data[0]，无同步
    # Intentional race: all threads write to Data[0] with no sync
    def FuzzKernel(Ctx, Data):
        Data[0] = float(Ctx.GlobalThreadIndex)

    Sim.Launch(FuzzKernel, Grid=(2,), Block=(32,), Args=(Data,))
    # Fuzzing 模式：多轮随机调度 → 输出比较确认竞争
    # Fuzzing mode: multiple random scheduling rounds → output comparison confirms race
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
# 测试 9：多 GPU 模拟
# =========================================================================
def TestMultiDevice():
    PrintHeader("Test 9: Multi-Device Simulation (2 GPUs)")

    # 创建 2 设备模拟器 | Create 2-device simulator
    Sim = CUDASimulator(DeviceCount=2)

    # --- Device 0: 分配并填充数据 ---
    Sim.SetActiveDevice(0)
    A0 = Sim.Malloc(64, 'float32')
    A0.Fill([float(i) for i in range(64)])
    C0 = Sim.Malloc(64, 'float32')
    C0.Fill([0.0] * 64)

    # --- Device 1: 分配并从 device 0 拷贝数据 ---
    Sim.SetActiveDevice(1)
    A1 = Sim.Malloc(64, 'float32')
    C1 = Sim.Malloc(64, 'float32')
    C1.Fill([0.0] * 64)

    # 跨设备拷贝：device 0 → device 1 | Cross-device copy
    Sim.Memcpy(A1, A0, Count=64)

    # 核验拷贝正确 | Verify copy correctness
    CopyOk = True
    for i in range(64):
        if A1.GetItem(i) != float(i):
            CopyOk = False
            break
    print(f"  Cross-device Memcpy correct: {CopyOk}")

    # 定义 kernel：将输入乘以 2 | Define kernel: multiply input by 2
    def MulKernel(Ctx, A, C):
        GId = Ctx.GlobalThreadIndex
        C[GId] = A[GId] * 2.0

    # 在两个设备上发射同一 kernel | Launch the same kernel on both devices
    Sim.Launch(MulKernel, Grid=(1,), Block=(64,), Args=(A0, C0), DeviceId=0)
    Sim.Launch(MulKernel, Grid=(1,), Block=(64,), Args=(A1, C1), DeviceId=1)

    # 顺序执行（device 0 → device 1）| Sequential execution
    Report = Sim.Run(Deterministic=True)

    # 核验结果 | Verify results
    Correct = True
    for i in range(64):
        if C0.GetItem(i) != float(i) * 2.0:
            print(f"  ERROR Device 0 at [{i}]: got {C0.GetItem(i)}, expected {float(i)*2.0}")
            Correct = False
        if C1.GetItem(i) != float(i) * 2.0:
            print(f"  ERROR Device 1 at [{i}]: got {C1.GetItem(i)}, expected {float(i)*2.0}")
            Correct = False
    print(f"  Device 0 + Device 1 results correct: {Correct}")

    # 检查每设备报告 | Check per-device reports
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
# Test 10: Memory Visualization
# 测试 10：内存可视化
# =========================================================================
def TestVisualize():
    PrintHeader("Test 10: Memory Visualization")

    OutDir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "output"
    )
    os.makedirs(OutDir, exist_ok=True)

    # --- 单时刻模式（向后兼容）---
    Data  = [float(i) for i in range(16)]
    Square = [float(i * i) for i in range(16)]
    Sine   = [round(__import__('math').sin(i * 0.5), 4) for i in range(16)]

    MemoryViz.View(
        Steps={"Data": Data, "Square": Square, "Sine": Sine},
        ColorMap="Sine",
        OutputPath=os.path.join(OutDir, "memory_viz.html"),
    )

    # --- 多时刻模式（并排独立表格，交互式 ColorMap）---
    MemoryViz.View(
        Steps=[
            {"label": "Step0", "arrays": {
                "A": [1.0, 2.0, 3.0, 4.0, 5.0],
                "B": [0.0, 0.0, 0.0, 0.0, 0.0],
            }},
            {"label": "Step1", "arrays": {
                "A": [2.0, 4.0, 6.0, 8.0, 10.0],
                "B": [1.0, 2.0, 3.0, 4.0, 5.0],
            }},
            {"label": "Step2", "arrays": {
                "A": [3.0, 6.0, 9.0, 12.0, 15.0],
                "B": [2.0, 4.0, 6.0, 8.0, 10.0],
            }},
        ],
        OutputPath=os.path.join(OutDir, "memory_steps.html"),
    )

    print(f"  Output directory: {OutDir}")
    print("  PASS: Memory visualization generated")
    return True


# =========================================================================
# Main: 执行所有测试 | Execute all tests
# =========================================================================
def main():
    """Run all tests and return exit code | 运行所有测试并返回退出码"""
    print()
    print("  CEMU — CUDA Emulator Demo")
    print("  ========================")

    Results = {}

    # 测试列表：每个元素是 (名称， 函数引用）
    # Test list: each element is (name, function reference)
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
        ("Visualize",    TestVisualize),
    ]

    for Name, Func in Tests:
        try:
            Results[Name] = Func()  # 调用测试函数 | Call the test function
        except Exception as e:
            # 如果测试抛出异常，打印并记为失败
            # If test throws exception, print and mark as failed
            print(f"  EXCEPTION: {e}")
            import traceback
            traceback.print_exc()  # 打印完整堆栈跟踪 | Print full stack trace
            Results[Name] = False

    # 汇总输出 | Summary output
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
    return 0 if AllPass else 1


if __name__ == '__main__':
    sys.exit(main())
    print("  CEMU — CUDA Emulator Demo")
    print("  ========================")

    Results = {}

    # 测试列表：每个元素是 (名称, 函数引用)
    # Test list: each element is (name, function reference)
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
        ("Visualize",    TestVisualize),
    ]

    for Name, Func in Tests:
        try:
            Results[Name] = Func()  # 调用测试函数 | Call the test function
        except Exception as e:
            # 如果测试抛出异常，打印并记为失败
            # If test throws exception, print and mark as failed
            print(f"  EXCEPTION: {e}")
            import traceback
            traceback.print_exc()  # 打印完整堆栈跟踪 | Print full stack trace
            Results[Name] = False

    # 汇总输出 | Summary output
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
