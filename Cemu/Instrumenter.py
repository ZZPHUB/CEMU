import ast
import inspect
import textwrap


class Instrumenter:
    """
    Transforms user kernel functions into generator functions
    that yield at every memory access and synchronization point.
    """

    @staticmethod
    def Transform(KernelFunc):
        """
        Parse the kernel function's AST and rewrite memory/sync operations.

        Transformation rules:

          Val = Buf[Idx]               →  Val = yield from Buf._CemuRead(Idx, Ctx)
          Buf[Idx] = Value             →  yield from Buf._CemuWrite(Idx, Value, Ctx)
          Ctx.SyncThreads()            →  yield from Ctx._CemuSync()
          Arithmetic / control flow    →  Unchanged

        @param KernelFunc:  User-defined kernel (callable)
        @return:            Generator function with same signature

        Raises TypeError if KernelFunc is not a function.
        """
        if not callable(KernelFunc):
            raise TypeError(f"KernelFunc must be callable, got {type(KernelFunc)}")

        try:
            Source = inspect.getsource(KernelFunc)
        except (TypeError, OSError) as e:
            raise TypeError(f"Cannot get source of kernel function: {e}")

        Source = textwrap.dedent(Source)

        # Preserve the original module and globals
        GlobalVars = {}
        if hasattr(KernelFunc, '__globals__'):
            GlobalVars = dict(KernelFunc.__globals__)

        # Parse AST
        try:
            Tree = ast.parse(Source)
        except SyntaxError as e:
            raise TypeError(f"Syntax error in kernel function: {e}")

        # Apply transformation
        Transformer = _KernelTransformer()
        Transformer.visit(Tree)
        ast.fix_missing_locations(Tree)

        # Compile and execute
        try:
            Code = compile(Tree, '<kernel>', 'exec')
        except Exception as e:
            raise TypeError(f"Failed to compile transformed kernel: {e}")

        LocalVars = {}
        try:
            exec(Code, GlobalVars, LocalVars)
        except Exception as e:
            raise TypeError(f"Failed to exec transformed kernel: {e}")

        # Find the function in local vars
        FuncName = KernelFunc.__name__
        if FuncName not in LocalVars:
            raise TypeError(f"Transformed function '{FuncName}' not found")

        TransformedFn = LocalVars[FuncName]

        # The function is now a generator (contains yield)
        return TransformedFn


class _KernelTransformer(ast.NodeTransformer):
    """
    AST transformer that rewrites subscript accesses, SyncThreads calls,
    and injects branch instrumentation for divergence tracking.
    """

    def __init__(self):
        self._NextBranchSite = 0

    def visit_FunctionDef(self, Node):
        """
        Ensure the function body handles the special 'yield from' pattern.
        """
        self.generic_visit(Node)
        return Node

    def visit_Assign(self, Node):
        """
        Transform: Buf[Idx] = Value  →  yield from Buf._CemuWrite(Idx, Value, Ctx)

        Only applies when the sole target is a Subscript node.
        For regular assignments, visit children normally.
        """
        if len(Node.targets) == 1 and isinstance(Node.targets[0], ast.Subscript):
            Target = Node.targets[0]
            SubscriptValue = Target.value
            SubscriptSlice = Target.slice

            # Transform the value expression (RHS) — may contain subscripts
            NewValue = self.visit(Node.value)

            # Build: yield from SubscriptValue._CemuWrite(SubscriptSlice, NewValue, Ctx)
            WriteCall = ast.Call(
                func=ast.Attribute(
                    value=SubscriptValue,
                    attr='_CemuWrite',
                    ctx=ast.Load()
                ),
                args=[
                    SubscriptSlice,
                    NewValue,
                    ast.Name(id='Ctx', ctx=ast.Load())
                ],
                keywords=[]
            )

            YieldFromNode = ast.YieldFrom(value=WriteCall)

            return ast.Expr(value=YieldFromNode)

        # For regular assignments (not subscript targets), visit children
        return self.generic_visit(Node)

    def visit_Subscript(self, Node):
        """
        Transform: Buf[Idx] in expression context → yield from Buf._CemuRead(Idx, Ctx)

        This is called for subscript reads (subscripts in RHS expressions).
        Subscript writes (LHS of assign) are handled in visit_Assign.
        """
        # Visit children first (may contain nested subscripts)
        Node = self.generic_visit(Node)

        SubscriptValue = Node.value
        SubscriptSlice = Node.slice

        # Build: SubscriptValue._CemuRead(SubscriptSlice, Ctx)
        ReadCall = ast.Call(
            func=ast.Attribute(
                value=SubscriptValue,
                attr='_CemuRead',
                ctx=ast.Load()
            ),
            args=[
                SubscriptSlice,
                ast.Name(id='Ctx', ctx=ast.Load())
            ],
            keywords=[]
        )

        # Wrap in yield from
        return ast.YieldFrom(value=ReadCall)

    def visit_Call(self, Node):
        """
        Transform: Ctx.SyncThreads() in Expr context → yield from Ctx._CemuSync()

        Also handles SyncThreads in other contexts (should not normally happen).
        """
        # Check if this is Ctx.SyncThreads()
        if (isinstance(Node.func, ast.Attribute) and
                isinstance(Node.func.value, ast.Name) and
                Node.func.value.id == 'Ctx' and
                Node.func.attr == 'SyncThreads'):

            # Build: Ctx._CemuSync()
            SyncCall = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='Ctx', ctx=ast.Load()),
                    attr='_CemuSync',
                    ctx=ast.Load()
                ),
                args=[],
                keywords=[]
            )

            return ast.YieldFrom(value=SyncCall)

        # For other calls, visit children
        return self.generic_visit(Node)

    def visit_Expr(self, Node):
        """
        Handle Expr(Call(...)) for statement-level function calls.

        Transforms:
          Ctx.SyncThreads()  →  yield from Ctx._CemuSync()
        """
        if isinstance(Node.value, ast.Call):
            NewValue = self.visit(Node.value)
            if isinstance(NewValue, ast.YieldFrom):
                return ast.Expr(value=NewValue)

        return self.generic_visit(Node)

    def visit_If(self, Node):
        """
        Inject divergence tracking at each branch point.

        Transforms:
          if cond:              if cond:
            body        →        yield from Ctx._CemuBranchEnter(N, 'if')
                                 body
          else:                 else:
            else_body            yield from Ctx._CemuBranchEnter(N, 'else')
                                 else_body

        elif is handled naturally: it's an If node nested in orelse.
        Each If node gets a unique BranchSite ID from _NextBranchSite.
        """
        SiteId = self._NextBranchSite
        self._NextBranchSite += 1

        # Recursively transform children first (subscripts, nested ifs, etc.)
        self.generic_visit(Node)

        BuildBranchEnter = lambda path: ast.Expr(value=ast.YieldFrom(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='Ctx', ctx=ast.Load()),
                    attr='_CemuBranchEnter',
                    ctx=ast.Load()
                ),
                args=[
                    ast.Constant(value=SiteId),
                    ast.Constant(value=path),
                ],
                keywords=[]
            )
        ))

        Node.body.insert(0, BuildBranchEnter('if'))

        if Node.orelse:
            Node.orelse.insert(0, BuildBranchEnter('else'))

        return Node
