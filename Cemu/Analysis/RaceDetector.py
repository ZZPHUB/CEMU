# ============================================================
# CEMU RaceDetector — Data Race Detection
# CEMU 竞争检测器 — 数据竞争检测
# ============================================================
# 提供两种竞争检测策略：
# Two strategies for data race detection:
#   1. Trace 分析：基于 AccessRecord 的 Epoch + 地址冲突
#      Trace analysis: epoch + address conflicts from AccessRecords
#   2. Fuzzing 比较：跨随机调度轮次的输出快照比较
#      Fuzz comparison: cross-round output snapshot comparison

from collections import defaultdict  # 标准库：当 key 不存在时自动创建默认值的字典
from Cemu.Memory import AccessRecord


class RaceRecord:
    """
    A detected race condition.
    一个检测到的数据竞争。
    
    记录竞争的地址、涉及的 Warp、访问类型和确认状态。
    """

    def __init__(self, Addr, WarpIds, AccessType, IsCrossBlock=False,
                 Epoch=None, ValueSet=None, Confirmed=False):
        """
        :param Addr:         竞争的内存地址（元素索引）| Memory address
        :param WarpIds:      涉事 Warp 标签列表，如 ["Block0.Warp1"]
        :param AccessType:   访问类型："ReadWrite" 或 "WriteWrite"
        :param IsCrossBlock: 是否跨 Block 竞争
        :param Epoch:        Epoch 号（跨 Block 或 Fuzzing 确认时为 None）
        :param ValueSet:     Fuzzing 中观察到的不同值集合 | Set of differing values from fuzzing
        :param Confirmed:    Fuzzing 是否确认 | Whether confirmed by fuzzing
        """
        self.Addr = Addr
        self.WarpIds = WarpIds
        self.AccessType = AccessType
        self.IsCrossBlock = IsCrossBlock
        self.Epoch = Epoch
        self.ValueSet = ValueSet
        self.Confirmed = Confirmed

    def __repr__(self):
        return (f"RaceRecord(Addr={self.Addr}, WarpIds={self.WarpIds}, "
                f"Type={self.AccessType}, CrossBlock={self.IsCrossBlock}, "
                f"Epoch={self.Epoch}, Confirmed={self.Confirmed})")


class RaceDetector:
    """
    Multi-strategy race detection.
    多策略竞争检测。
    
    Strategy 1 — Trace Analysis (确定性模式):
      对 Trace 中的 AccessRecord 按 (BlockId, Epoch) 分组。
      如果同一 Epoch 内多个 Warp 访问同一地址且至少一个是写 → 竞争。
      跨 Block 的全局内存冲突也检测。
    
    Strategy 2 — Fuzz Output Comparison (Fuzzing 模式):
      比较各随机调度轮的输出快照，同一地址出现不同值 → 确认为竞争。
    """

    @staticmethod
    def FromTrace(AccessTrace, BlockCount, WarpCount):
        """
        从执行 Trace 中检测竞争。
        Run trace-based race detection on the execution trace.
        
        :param AccessTrace: list of AccessRecord/BranchRecord（自动过滤非 AccessRecord）
        :param BlockCount:  Block 数量
        :param WarpCount:   每 Block Warp 数
        :return: list[RaceRecord]
        """
        Results = []

        # === 策略 1A: 同 Block、同 Epoch、跨 Warp 竞争 ===
        # Strategy 1A: Same block, same epoch, cross-warp
        
        # defaultdict(list): 当 key 不存在时自动创建空列表
        # defaultdict(list): auto-creates empty list when key doesn't exist
        ByBlockEpoch = defaultdict(list)
        for Rec in AccessTrace:
            # 跳过非 AccessRecord（如 BranchRecord、SyncRecord）
            if not isinstance(Rec, AccessRecord):
                continue
            ByBlockEpoch[(Rec.BlockId, Rec.Epoch)].append(Rec)

        for (Bid, Epoch), Recs in ByBlockEpoch.items():
            ByAddr = defaultdict(list)
            for R in Recs:
                ByAddr[R.Address].append(R)
            for Addr, Accesses in ByAddr.items():
                HasWrite = any(A.IsWrite for A in Accesses)
                if not HasWrite:
                    continue
                UniqueWarps = set(A.WarpId for A in Accesses)
                UniqueWarpLabels = sorted([f"Block{Bid}.Warp{W}" for W in UniqueWarps])
                if len(UniqueWarps) >= 2:
                    Types = set()
                    if any(not A.IsWrite for A in Accesses):
                        Types.add("ReadWrite")
                    if sum(1 for A in Accesses if A.IsWrite) >= 2:
                        Types.add("WriteWrite")
                    AccessType = "/".join(sorted(Types))
                    Results.append(RaceRecord(
                        Addr=Addr,
                        WarpIds=UniqueWarpLabels,
                        AccessType=AccessType,
                        IsCrossBlock=False,
                        Epoch=Epoch,
                        Confirmed=False
                    ))

        # === 策略 1B: 跨 Block 全局内存竞争 ===
        # Strategy 1B: Cross-block, same global address
        ByAddress = defaultdict(list)
        for Rec in AccessTrace:
            if not isinstance(Rec, AccessRecord) or Rec.MemoryType != 'global':
                continue
            ByAddress[Rec.Address].append(Rec)

        for Addr, Accesses in ByAddress.items():
            HasWrite = any(A.IsWrite for A in Accesses)
            if not HasWrite:
                continue
            UniqueBlocks = set(A.BlockId for A in Accesses)
            if len(UniqueBlocks) < 2:
                continue
            UniqueWarpLabels = sorted(set(
                f"Block{A.BlockId}.Warp{A.WarpId}" for A in Accesses
            ))
            Types = set()
            if any(not A.IsWrite for A in Accesses):
                Types.add("ReadWrite")
            if sum(1 for A in Accesses if A.IsWrite) >= 2:
                Types.add("WriteWrite")
            AccessType = "/".join(sorted(Types))
            # 避免与策略 1A 的结果重复 | Avoid duplicates from Strategy 1A
            AlreadyExists = any(
                R.Addr == Addr and not R.IsCrossBlock and R.Epoch is not None
                for R in Results
            )
            if not AlreadyExists:
                Results.append(RaceRecord(
                    Addr=Addr,
                    WarpIds=UniqueWarpLabels,
                    AccessType=AccessType,
                    IsCrossBlock=True,
                    Epoch=None,
                    Confirmed=False
                ))

        return Results

    @staticmethod
    def FromFuzzSnapshots(Snapshots, AccessTrace):
        """
        Fuzzing 竞争检测：跨轮比较输出快照。
        Fuzz-based race detection: cross-round output comparison.
        
        如果同一地址在不同随机调度轮中出现不同值 → 竞争的"确认"证据。
        If an address has different values across rounds → confirmed race.
        
        :param Snapshots:   list of dict {BufferId: list[values]}，每轮一个
        :param AccessTrace: 最后一轮的 Trace（用于关联 Warp 信息）
        :return: list[RaceRecord]（Confirmed=True）
        """
        if not Snapshots or len(Snapshots) < 2:
            return []

        Results = []

        for BufId in Snapshots[0]:
            Length = len(Snapshots[0][BufId])
            for AddrIdx in range(Length):
                ValueSet = set()
                for Snap in Snapshots:
                    ValueSet.add(Snap[BufId][AddrIdx])
                if len(ValueSet) > 1:
                    # 从 Trace 中找出写此地址的 Warp
                    WarpIds = set()
                    for Rec in AccessTrace:
                        if (isinstance(Rec, AccessRecord)
                                and Rec.BufferId == BufId
                                and Rec.Address == AddrIdx
                                and Rec.IsWrite):
                            WarpIds.add(f"Block{Rec.BlockId}.Warp{Rec.WarpId}")
                    BlockSet = set()
                    for Rec in AccessTrace:
                        if (isinstance(Rec, AccessRecord)
                                and Rec.BufferId == BufId
                                and Rec.Address == AddrIdx
                                and Rec.IsWrite):
                            BlockSet.add(Rec.BlockId)
                    IsCrossBlock = len(BlockSet) > 1
                    AccessType = "WriteWrite" if len(BlockSet) > 0 else "ReadWrite"

                    Results.append(RaceRecord(
                        Addr=AddrIdx,
                        WarpIds=sorted(WarpIds),
                        AccessType=AccessType,
                        IsCrossBlock=IsCrossBlock,
                        Epoch=None,
                        ValueSet=ValueSet,
                        Confirmed=True  # Fuzzing 确认 | Confirmed by fuzzing
                    ))

        return Results
