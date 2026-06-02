# ============================================================
# CEMU Package Initialization
# CEMU 包初始化
# ============================================================

# 从 Simulator 模块导入主模拟器类
# Import the main simulator class from the Simulator module
from Cemu.Simulator import CUDASimulator

# 从 Memory 模块导入内存相关的所有类
# Import all memory-related classes from the Memory module
from Cemu.Memory import DeviceBuffer, SharedArray, AccessRecord, SyncRecord, BranchRecord

# 从 Context 模块导入线程上下文和死锁异常
# Import thread context and deadlock exception from the Context module
from Cemu.Context import KernelContext, DeadlockError

# 从 Report 模块导入报告类
# Import report classes from the Report module
from Cemu.Report import DeviceReport, MultiGPUReport
from Cemu.Visualizer import MemoryViz

# 从 Analysis 各模块导入所有分析器
# Import all analyzers from the Analysis submodules
from Cemu.Analysis.RaceDetector import RaceDetector, RaceRecord
from Cemu.Analysis.BankAnalyzer import BankAnalyzer
from Cemu.Analysis.CoalescingAnalyzer import CoalescingAnalyzer
from Cemu.Analysis.DivergenceAnalyzer import DivergenceAnalyzer
from Cemu.Analysis.OccupancyCalculator import OccupancyCalculator

# __all__ 定义了 from Cemu import * 时导出的所有公开符号
# __all__ defines all public symbols exported by "from Cemu import *"
__all__ = [
    'CUDASimulator',          # 统一单/多 GPU 模拟器 | Unified single/multi-GPU simulator
    'MultiGPUReport',         # 多 GPU 聚合报告 | Aggregated multi-GPU report
    'DeviceBuffer',           # 全局内存缓冲区 | Global memory buffer
    'SharedArray',            # 共享内存（Block 内） | Per-block shared memory
    'AccessRecord',           # 内存访问记录 | Memory access record
    'SyncRecord',             # 同步记录（__syncthreads） | Synchronization record
    'BranchRecord',           # 分支记录（发散追踪） | Branch record for divergence tracking
    'KernelContext',          # 线程上下文 | Per-thread execution context
    'DeadlockError',          # 死锁异常 | Deadlock exception
    'MemoryViz',              # 内存可视化器 | Memory visualizer
    'DeviceReport',           # 单设备诊断报告 | Single-device diagnostic report
    'RaceDetector',           # 数据竞争检测器 | Data race detector
    'RaceRecord',             # 竞争记录 | Race condition record
    'BankAnalyzer',           # Bank 冲突分析器 | Shared memory bank conflict analyzer
    'CoalescingAnalyzer',     # 合并访问分析器 | Global memory coalescing analyzer
    'DivergenceAnalyzer',     # Warp 发散分析器 | Warp divergence analyzer
    'OccupancyCalculator',    # 占用率计算器 | Theoretical occupancy calculator
]
