# ============================================================
# CEMU Instrumenter Module — AST Transformation Engine
# CEMU 插桩模块 — AST 变换引擎
# ============================================================
# 核心功能：将用户 kernel 函数中的普通 Python 下标操作
# （Buf[Idx] 读/写）和同步调用（SyncThreads()）
# 变换为 yield from 生成器调用，使调度器能在每次访存时介入。
#
# Core: Transforms user kernel functions — normal Python subscript
# operations (Buf[Idx] read/write) and sync calls (SyncThreads())
# into yield from generator calls, letting the scheduler interpose
# at every memory access.
#
# Python 的 AST（抽象语法树）是源码的结构化表示。
# Python's AST (Abstract Syntax Tree) is a structured representation of source code.
# ast.parse() → AST 树 → ast.NodeTransformer → 修改树 → compile() → 新函数
# ast.parse() → AST tree → ast.NodeTransformer → modify tree → compile() → new function

import ast      # 标准库：抽象语法树操作 | Standard library: Abstract Syntax Tree operations
import inspect  # 标准库：反射，获取函数源码 | Standard library: reflection, get function source
import textwrap # 标准库：处理文本缩进 | Standard library: handle text indentation


class Instrumenter:
    """
    Transforms user kernel functions into generator functions
    that yield at every memory access and synchronization point.
    
    将用户 kernel 函数变换为生成器函数，在每次内存访问和
    同步点 yield（暂停），让调度器可以切换线程。
    """
    
    # @staticmethod 装饰器：这个方法不需要 self 参数，可以直接通过类名调用
    # @staticmethod decorator: this method doesn't need self, callable via class name
    @staticmethod
    def Transform(KernelFunc):
        """
        解析 kernel 函数的 AST 并重写内存/同步操作。
        Parse the kernel function's AST and rewrite memory/sync operations.
        
        变换规则 | Transformation rules:
          Val = Buf[Idx]               →  Val = yield from Buf._CemuRead(Idx, Ctx)
          Buf[Idx] = Value             →  yield from Buf._CemuWrite(Idx, Value, Ctx)
          Ctx.SyncThreads()            →  yield from Ctx._CemuSync()
          if/else                      →  at each branch body start, inject:
                                            yield from Ctx._CemuBranchEnter(N, 'if'/'else')
          Arithmetic / control flow    →  Unchanged
        
        :param KernelFunc:  用户定义的 kernel（必须是可调用的函数）
                            User-defined kernel (must be a callable function)
        :return:            变换后的生成器函数（调用后返回生成器对象）
                            Transformed generator function (returns a generator object when called)
        :raises TypeError:  如果 KernelFunc 不可调用、无法获取源码或变换失败
                            If KernelFunc is not callable, source cannot be read, or transform fails
        """
        # ---------- 输入校验 | Input validation ----------
        if not callable(KernelFunc):
            raise TypeError(f"KernelFn must be callable, got {type(KernelFunc)}")

        # ---------- 阶段 1: 获取函数源码 | Phase 1: Get function source code ----------
        try:
            # inspect.getsource() 通过函数对象的 __code__ 属性定位源文件行号
            # inspect.getsource() locates source file lines via __code__ attribute
            Source = inspect.getsource(KernelFunc)
        except (TypeError, OSError) as e:
            raise TypeError(f"Cannot get source of kernel function: {e}")

        # textwrap.dedent() 移除不必要的缩进（如果函数是类的方法）
        # textwrap.dedent() removes unnecessary indentation (e.g. if function is a method)
        Source = textwrap.dedent(Source)

        # 保存原函数的 globals 字典（包含 import 的模块、全局变量等）
        # Save the original function's globals dict (contains imported modules, globals, etc.)
        GlobalVars = {}
        if hasattr(KernelFunc, '__globals__'):
            GlobalVars = dict(KernelFunc.__globals__)

        # ---------- 阶段 2: 解析 AST | Phase 2: Parse AST ----------
        try:
            # ast.parse() 将源码字符串解析为 AST 节点树
            # ast.parse() parses source string into an AST node tree
            # 返回 ast.Module → body[0] 是 ast.FunctionDef
            Tree = ast.parse(Source)
        except SyntaxError as e:
            raise TypeError(f"Syntax error in kernel function: {e}")

        # ---------- 阶段 3: 遍历并改写 AST | Phase 3: Traverse and rewrite AST ----------
        Transformer = _KernelTransformer()
        # visit() 启动递归遍历，自动调用 visit_* 方法
        # visit() starts recursive traversal, automatically calls visit_* methods
        Transformer.visit(Tree)
        
        # 为新创建的 AST 节点补充行号/列号信息（compile 需要）
        # Fill in line/column info for newly created AST nodes (required by compile)
        ast.fix_missing_locations(Tree)

        # ---------- 阶段 4: 编译并创建新函数 | Phase 4: Compile and create new function ----------
        try:
            # compile() 将 AST 树编译为 Python 字节码
            # compile() compiles AST tree into Python bytecode
            Code = compile(Tree, '<kernel>', 'exec')
        except Exception as e:
            raise TypeError(f"Failed to compile transformed kernel: {e}")

        LocalVars = {}
        try:
            # exec() 执行字节码，将函数定义注入 LocalVars 字典
            # exec() executes bytecode, injects function definition into LocalVars dict
            exec(Code, GlobalVars, LocalVars)
        except Exception as e:
            raise TypeError(f"Failed to exec transformed kernel: {e}")

        # 从本地变量字典中取出与原函数同名的函数
        # Get the function with the same name as the original from local vars
        FuncName = KernelFunc.__name__
        if FuncName not in LocalVars:
            raise TypeError(f"Transformed function '{FuncName}' not found")

        TransformedFn = LocalVars[FuncName]

        # 检查变换后的函数是否为生成器函数
        # 如果 kernel 中没有任何需要变换的操作，变换后仍是普通函数，需抛出错误
        # Verify the transformed function is a generator function
        # If the kernel had no transformable ops, it stays a regular function → raise error
        if not inspect.isgeneratorfunction(TransformedFn):
            raise TypeError(
                f"Kernel '{FuncName}' contains no memory accesses, sync calls, "
                f"or branches. Kernels must have at least one such operation."
            )

        # 返回变换后的函数（注意：因为包含 yield，它是生成器函数）
        # Return the transformed function (note: because it contains yield, it's a generator function)
        return TransformedFn


class _KernelTransformer(ast.NodeTransformer):
    """
    AST transformer that rewrites subscript accesses, SyncThreads calls,
    and injects branch instrumentation for divergence tracking.
    
    AST 变换器，改写下标访问、SyncThreads 调用，
    并注入分支插桩用于发散追踪。
    
    继承自 ast.NodeTransformer，这是一个"访问者模式"实现：
    Inherits from ast.NodeTransformer, a "Visitor Pattern" implementation:
    - 遍历树时遇到每个节点，自动调用 visit_{节点类型}()
    - On traversal, automatically calls visit_{NodeType}() for each node
    - visit_{} 的返回值替换原始节点 | The return value replaces the original node
    - 未定义 visit_{} 的方法走 generic_visit() 递归子节点 | Undefined methods fall back to generic_visit()
    """

    def __init__(self):
        """
        初始化。ast.NodeTransformer 没有 __init__，我们自己加。
        Initialize. ast.NodeTransformer has no __init__, we add our own.
        """
        # _NextBranchSite 是分支点 ID 计数器
        # _NextBranchSite is the branch site ID counter
        # kernel 中每遇到一个 if 语句，ID 递增 1，确保每个分支点有唯一 ID
        # Each if statement increments this by 1, ensuring unique IDs per branch point
        self._NextBranchSite = 0

    def visit_FunctionDef(self, Node):
        """
        处理函数定义节点。
        Handle function definition nodes.
        
        NodeTransformer 不会自动进入 FunctionDef 的子节点
        （因为 FunctionDef 是语句容器），所以需要显式调用
        generic_visit 递归进去。
        NodeTransformer doesn't auto-traverse into FunctionDef children
        (since FunctionDef is a statement container), so we explicitly
        call generic_visit to recurse.
        
        :param Node: ast.FunctionDef — 函数定义节点
        :return:     ast.FunctionDef — 不变，但子节点已被变换
        """
        # generic_visit 遍历 Node 的所有子节点（函数体、参数等）
        # generic_visit traverses all child nodes (body, args, etc.)
        self.generic_visit(Node)
        return Node  # 返回原节点，不替换 FunctionDef | Return unchanged, don't replace

    def visit_Assign(self, Node):
        """
        变换赋值语句中的写操作 | Transform write operations in assignments.
        
        Buf[Idx] = Value  →  yield from Buf._CemuWrite(Idx, Value, Ctx)
        
        只处理赋值目标（等号左边）为 Subscript 的情况。
        普通赋值（如 x = 5）保持原样。
        Only handles when the assignment target (LHS) is a Subscript.
        Regular assignments (x = 5) are left unchanged.
        
        :param Node: ast.Assign — 赋值语句节点
        :return:     ast.Expr(YieldFrom(...)) — yield from 表达式语句
        """
        # len(Node.targets) = 1 且第一个目标是 ast.Subscript
        # 例如 C[GId] = Value 中，C[GId] 是 Subscript
        if len(Node.targets) == 1 and isinstance(Node.targets[0], ast.Subscript):
            Target = Node.targets[0]         # 左边的 C[GId] 节点
            SubscriptValue = Target.value    # 被下标的对象：Name('C')
            SubscriptSlice = Target.slice    # 下标索引：Name('GId')

            # self.visit(Node.value) 递归变换右值表达式
            # 右值中可能包含读操作（如 A[GId]），需要 visit_Subscript 处理
            NewValue = self.visit(Node.value)

            # === 构造 AST 节点 ===
            # Build: yield from SubscriptValue._CemuWrite(SubscriptSlice, NewValue, Ctx)
            #
            # ast.Call 表示函数调用 | ast.Call represents a function call
            # func=ast.Attribute(...) 表示 obj.method | ast.Attribute represents obj.method
            # value=SubscriptValue 即 Buf，attr='_CemuWrite' 即方法名
            WriteCall = ast.Call(
                func=ast.Attribute(
                    value=SubscriptValue,   # 调用方法的对象：C
                    attr='_CemuWrite',      # 方法名：_CemuWrite
                    ctx=ast.Load()          # 读取上下文 | Load context
                ),
                args=[
                    SubscriptSlice,  # 第一个参数：GId
                    NewValue,        # 第二个参数：变换后的右值
                    ast.Name(id='Ctx', ctx=ast.Load())  # 第三个参数：Ctx
                ],
                keywords=[]     # 关键字参数（无）| Keyword arguments (none)
            )

            # ast.YieldFrom 表示 yield from 表达式
            # 包装使这个调用变成生成器暂停点
            YieldFromNode = ast.YieldFrom(value=WriteCall)

            # ast.Expr 表示"表达式语句"，在 Python 中单独一行的表达式
            # ast.Expr represents an expression statement (expression on its own line)
            return ast.Expr(value=YieldFromNode)

        # 不是写操作（等号左边不是下标），递归进入子节点
        # Not a write operation, recurse into children
        return self.generic_visit(Node)

    def visit_AugAssign(self, Node):
        """
        变换增强赋值中的读写操作 | Transform augmented assignment (read-modify-write).
        
        Buf[Idx] += Value  →  yield from Buf._CemuWrite(Idx,
                                  (yield from Buf._CemuRead(Idx, Ctx)) + Value, Ctx)
        
        Python 的 AugAssign (+= -= *= /= 等) 是读取再写入的复合操作。
        Python's AugAssign (+= -= *= /= etc.) is a read-then-write compound operation.
        对于下标目标，我们需要分解为 _CemuRead + 运算 + _CemuWrite。
        
        :param Node: ast.AugAssign — 增强赋值节点
        :return:     ast.Expr(YieldFrom(...)) — yield from 表达式语句
        """
        if isinstance(Node.target, ast.Subscript):
            Target = Node.target
            SubscriptValue = Target.value   # 被下标的对象：Name('D')
            SubscriptSlice = Target.slice   # 下标索引：Name('Tid')

            # 构造 yield from SubscriptValue._CemuRead(SubscriptSlice, Ctx)
            ReadYield = ast.YieldFrom(value=ast.Call(
                func=ast.Attribute(
                    value=SubscriptValue, attr='_CemuRead', ctx=ast.Load()
                ),
                args=[SubscriptSlice, ast.Name(id='Ctx', ctx=ast.Load())],
                keywords=[]
            ))

            # 构造运算表达式：(yield from _CemuRead) OP Node.value
            # 例如 D[Tid] += 1.0 → (yield from D._CemuRead(...)) + 1.0
            BinOp = ast.BinOp(
                left=ReadYield,
                op=Node.op,               # += -= *= 等运算符 | operator
                right=self.visit(Node.value)  # 递归变换右值 | transform RHS
            )

            # 构造 yield from SubscriptValue._CemuWrite(SubscriptSlice, BinOp, Ctx)
            WriteCall = ast.Call(
                func=ast.Attribute(
                    value=SubscriptValue, attr='_CemuWrite', ctx=ast.Load()
                ),
                args=[
                    SubscriptSlice,
                    BinOp,
                    ast.Name(id='Ctx', ctx=ast.Load())
                ],
                keywords=[]
            )

            return ast.Expr(value=ast.YieldFrom(value=WriteCall))

        return self.generic_visit(Node)

    def visit_Subscript(self, Node):
        """
        变换表达式中的读操作 | Transform read operations in expressions.
        
        Val = Buf[Idx]  →  Val = yield from Buf._CemuRead(Idx, Ctx)
        
        这个 visit 由 generic_visit 自动触发：当遍历到赋值语句的右值
        中的 Subscript 节点时调用。
        This visit is auto-triggered by generic_visit when encountering
        Subscript nodes in RHS expressions.
        
        :param Node: ast.Subscript — 下标访问节点
        :return:     ast.YieldFrom — yield from 表达式
        """
        # 先递归处理子节点（应对嵌套下标如 A[B[0]]）
        # First recursively process children (handles nested subscripts)
        Node = self.generic_visit(Node)

        SubscriptValue = Node.value   # 被下标的对象 | Object being subscripted
        SubscriptSlice = Node.slice   # 下标索引 | Index expression

        # Build: SubscriptValue._CemuRead(SubscriptSlice, Ctx)
        # 构造 _CemuRead 方法调用 | Construct _CemuRead method call
        ReadCall = ast.Call(
            func=ast.Attribute(
                value=SubscriptValue,  # 调用方法的对象 | Object: A
                attr='_CemuRead',      # 方法名 | Method name: _CemuRead
                ctx=ast.Load()
            ),
            args=[
                SubscriptSlice,                 # 第一个参数：GId
                ast.Name(id='Ctx', ctx=ast.Load())  # 第二个参数：Ctx
            ],
            keywords=[]
        )

        # 返回 yield from 节点，嵌入到外层表达式中
        # Return yield from node, embedded into the outer expression
        # 例如：A[GId] + B[GId] 变成 (yield from ...) + (yield from ...)
        return ast.YieldFrom(value=ReadCall)

    def visit_Call(self, Node):
        """
        变换函数调用 | Transform function calls.
        
        将 Ctx.SyncThreads() 替换为 yield from Ctx._CemuSync()。
        Replaces Ctx.SyncThreads() with yield from Ctx._CemuSync().
        
        :param Node: ast.Call — 函数调用节点
        :return:     ast.YieldFrom 或原节点（非 SyncThreads 则不变）
        """
        # 检查是否是 Ctx.SyncThreads()
        # Check if this is Ctx.SyncThreads()
        # Node.func 的结构：Attribute(value=Name('Ctx'), attr='SyncThreads')
        # .value.id == 'Ctx' 表示调用者是 Ctx 变量
        # .attr == 'SyncThreads' 表示方法名
        if (isinstance(Node.func, ast.Attribute) and
                isinstance(Node.func.value, ast.Name) and
                Node.func.value.id == 'Ctx' and
                Node.func.attr == 'SyncThreads'):

            # 构造 Ctx._CemuSync() 调用 | Construct Ctx._CemuSync() call
            SyncCall = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='Ctx', ctx=ast.Load()),
                    attr='_CemuSync',           # 替换为内部方法 | Replace with internal method
                    ctx=ast.Load()
                ),
                args=[],
                keywords=[]
            )

            return ast.YieldFrom(value=SyncCall)

        # 不是 SyncThreads，递归进入子节点
        # Not SyncThreads, recurse into children
        return self.generic_visit(Node)

    def visit_Expr(self, Node):
        """
        处理表达式语句（单独一行的函数调用）。
        Handle expression statements (function calls on their own line).
        
        例如 Ctx.SyncThreads() 作为单独一行时，
        AST 中是 Expr(Call(Attribute(...)))。
        When Ctx.SyncThreads() is on its own line,
        the AST is Expr(Call(Attribute(...))).
        
        :param Node: ast.Expr — 表达式语句
        :return:     变换后的表达式语句或原样返回
        """
        # 如果表达式是一个函数调用 | If the expression is a function call
        if isinstance(Node.value, ast.Call):
            # visit() 会调用 visit_Call 处理
            # visit() will call visit_Call to process it
            NewValue = self.visit(Node.value)
            # 如果 visit_Call 返回了 YieldFrom，则包装为 Expr(YieldFrom)
            # If visit_Call returns a YieldFrom, wrap it in Expr
            if isinstance(NewValue, ast.YieldFrom):
                return ast.Expr(value=NewValue)

        return self.generic_visit(Node)

    def visit_If(self, Node):
        """
        在 if/else 分支点注入发散追踪代码。
        Inject divergence tracking at each if/else branch point.
        
        变换规则 | Transformation:
          if cond:         →    if cond:
            body                 yield from Ctx._CemuBranchEnter(N, 'if')
                                 body
          else:                 else:
            else_body            yield from Ctx._CemuBranchEnter(N, 'else')
                                 else_body
        
        elif 在 AST 中是 orelse 里嵌套的 If 节点，自然递归处理。
        elif in AST is an If node nested in orelse, handled naturally by recursion.
        
        :param Node: ast.If — if 语句节点
        :return:     ast.If — 插桩后的 if 节点
        """
        # 为当前 if 分配唯一分支点 ID | Assign unique branch site ID
        SiteId = self._NextBranchSite
        self._NextBranchSite += 1

        # 先递归变换子节点（内部的下标操作、嵌套 if 等）
        # First recursively transform children (subscripts, nested ifs, etc.)
        self.generic_visit(Node)

        # list.insert(0, ...) 在列表头部插入元素
        # list.insert(0, ...) inserts at the beginning of the list
        Node.body.insert(0, self._BuildBranchEnter(SiteId, 'if'))     # if 分支体开头插入

        if Node.orelse:
            Node.orelse.insert(0, self._BuildBranchEnter(SiteId, 'else'))  # else 分支体开头插入

        return Node

    def visit_While(self, Node):
        """
        在 while 循环体开头和结尾注入发散追踪代码。
        Inject divergence tracking at both start and end of while loop bodies.
        
        变换 | Transformation:
          while cond:          while cond:
            body         →       yield from Ctx._CemuBranchEnter(N, 'while')   ← body start
                                 body
                                 yield from Ctx._CemuBranchEnter(N, 'while_back')  ← body end
        
        while_body 记录"进入循环体"的次数，while_back 记录"完成一次迭代后回到条件判断"的次数。
        两者之差 (while - while_back) 表示"最后一次进入后未返回"的次数 = 1。
        不同线程的迭代次数不同时 → Counter 不同 → 发散。
        
        :param Node: ast.While — while 语句节点
        :return:     ast.While — 插桩后的节点
        """
        SiteId = self._NextBranchSite
        self._NextBranchSite += 1

        self.generic_visit(Node)

        # 在循环体开头插入 body entry | Insert at start of loop body
        Node.body.insert(0, self._BuildBranchEnter(SiteId, 'while'))
        # 在循环体末尾插入 loop-back（append 到 body 末尾）
        # Insert loop-back at end of body (via append)
        Node.body.append(self._BuildBranchEnter(SiteId, 'while_back'))

        return Node

    def visit_For(self, Node):
        """
        在 for 循环体开头和结尾注入发散追踪代码。
        Inject divergence tracking at both start and end of for loop bodies.
        
        变换 | Transformation:
          for x in iter:       for x in iter:
            body         →       yield from Ctx._CemuBranchEnter(N, 'for')   ← body start
                                 body
                                 yield from Ctx._CemuBranchEnter(N, 'for_back')  ← body end
        
        for_body 记录"进入循环体"的次数，for_back 记录"完成一次迭代后回到 for"的次数。
        不同线程迭代次数不同时 → Counter 不同 → 发散。
        
        :param Node: ast.For — for 语句节点
        :return:     ast.For — 插桩后的节点
        """
        SiteId = self._NextBranchSite
        self._NextBranchSite += 1

        self.generic_visit(Node)

        Node.body.insert(0, self._BuildBranchEnter(SiteId, 'for'))
        Node.body.append(self._BuildBranchEnter(SiteId, 'for_back'))

        return Node

    def _BuildBranchEnter(self, SiteId, Path):
        """
        构造 yield from Ctx._CemuBranchEnter(SiteId, Path) 的 AST 节点。
        Build AST node for yield from Ctx._CemuBranchEnter(SiteId, Path).
        
        :param SiteId: int — 分支点唯一 ID
        :param Path:   str — 路径名（'if', 'else', 'while', 'for' 等）
        :return:       ast.Expr(YieldFrom(Call(...))) 节点
        """
        return ast.Expr(value=ast.YieldFrom(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='Ctx', ctx=ast.Load()),
                    attr='_CemuBranchEnter',
                    ctx=ast.Load()
                ),
                args=[
                    ast.Constant(value=SiteId),
                    ast.Constant(value=Path),
                ],
                keywords=[]
            )
        ))
