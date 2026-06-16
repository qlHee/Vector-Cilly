"""Semantic analysis pass for Vector Cilly.

Walks the AST after parsing and before execution to catch a class of errors
statically: use of undefined variables, redeclaration of a `let` binding in the
same scope, `break`/`continue` outside a loop, `return` outside a function,
calling a non-function builtin, wrong argument count for user functions, and
matrix-multiplication shape mismatches that are decidable from literals.

All diagnostics carry the offending node's line:column. Collecting them in a
list (rather than raising on the first) lets tools report several at once.
"""

from .ast import NodeType


BUILTIN_ARITY = {
    "print": None,
    "shape": 1,
    "zeros": None,
    "ones": None,
    "full": None,
    "eye": 1,
    "range": None,
    "arange": None,
    "linspace": 3,
    "reshape": None,
    "sum": 1,
    "len": 1,
    "dot": 2,
    "transpose": 1,
    "sparse": 1,
    "dense": 1,
    "nnz": 1,
    "inverse": 1,
    "inv": 1,
    "det": 1,
    "permute": 2,
    "sin": 1,
    "cos": 1,
    "exp": 1,
    "log": 1,
    "variable": None,
    "grad": 2,
    "value": 1,
    "plot": None,
    "imshow": 2,
}


class SemanticError(ValueError):
    pass


class FunctionInfo:
    def __init__(self, arity):
        self.arity = arity


_UNDEFINED = object()


class Scope:
    def __init__(self, parent=None):
        self.parent = parent
        self.names = {}

    def declare(self, name, info=None):
        self.names[name] = info

    def resolve(self, name):
        """Return the binding info, or _UNDEFINED if the name is not in scope.

        A declared-but-untyped variable binds to None, which is distinct from
        _UNDEFINED, so plain assignments are not mistaken for undefined reads."""
        scope = self
        while scope is not None:
            if name in scope.names:
                return scope.names[name]
            scope = scope.parent
        return _UNDEFINED

    def has_local(self, name):
        return name in self.names


class SemanticAnalyzer:
    def __init__(self):
        self.errors = []
        self.global_scope = Scope()
        for name, arity in BUILTIN_ARITY.items():
            self.global_scope.declare(name, FunctionInfo(arity))
        self.loop_depth = 0
        self.func_depth = 0

    def report(self, node, message):
        line = getattr(node, "line", None)
        if line is not None:
            self.errors.append(f"semantic error at {node.line}:{node.column}: {message}")
        else:
            self.errors.append(f"semantic error: {message}")

    def analyze(self, program):
        self.visit_body(program.get("body"), self.global_scope)
        if self.errors:
            raise SemanticError("\n".join(self.errors))
        return True

    def visit_body(self, body, scope):
        # Pre-declare top-level functions so mutual recursion type-checks.
        for stmt in body:
            if stmt.type == NodeType.FUNCTION_DEF:
                scope.declare(stmt.get("name"), FunctionInfo(len(stmt.get("params"))))
        for stmt in body:
            self.visit(stmt, scope)

    def visit(self, node, scope):
        handler = getattr(self, "visit_" + node.type.name.lower(), None)
        if handler is not None:
            handler(node, scope)

    # -- statements -----------------------------------------------------

    def visit_block(self, node, scope):
        self.visit_body(node.get("body"), Scope(parent=scope))

    def visit_assign(self, node, scope):
        self.visit(node.get("value"), scope)
        if node.get("declare") and scope.has_local(node.get("name")):
            self.report(node, f"variable '{node.get('name')}' already declared in this scope")
        scope.declare(node.get("name"))

    def visit_index_assign(self, node, scope):
        self.visit(node.get("target"), scope)
        self.visit(node.get("value"), scope)

    def visit_expr_stmt(self, node, scope):
        self.visit(node.get("expression"), scope)

    def visit_if(self, node, scope):
        self.visit(node.get("condition"), scope)
        self.visit(node.get("then_branch"), scope)
        if node.get("else_branch") is not None:
            self.visit(node.get("else_branch"), scope)

    def visit_while(self, node, scope):
        self.visit(node.get("condition"), scope)
        self.loop_depth += 1
        self.visit(node.get("body"), scope)
        self.loop_depth -= 1

    def visit_for(self, node, scope):
        self.visit(node.get("iterable"), scope)
        inner = Scope(parent=scope)
        inner.declare(node.get("var"))
        self.loop_depth += 1
        self.visit(node.get("body"), inner)
        self.loop_depth -= 1

    def visit_function_def(self, node, scope):
        if not scope.has_local(node.get("name")):
            scope.declare(node.get("name"), FunctionInfo(len(node.get("params"))))
        self.analyze_function(node, scope)

    def analyze_function(self, node, scope):
        inner = Scope(parent=scope)
        for param in node.get("params"):
            inner.declare(param)
        self.func_depth += 1
        saved_loop = self.loop_depth
        self.loop_depth = 0
        self.visit_body(node.get("body").get("body"), inner)
        self.loop_depth = saved_loop
        self.func_depth -= 1

    def visit_return(self, node, scope):
        if self.func_depth == 0:
            self.report(node, "'return' outside of a function")
        if node.get("value") is not None:
            self.visit(node.get("value"), scope)

    def visit_break(self, node, scope):
        if self.loop_depth == 0:
            self.report(node, "'break' outside of a loop")

    def visit_continue(self, node, scope):
        if self.loop_depth == 0:
            self.report(node, "'continue' outside of a loop")

    # -- expressions ----------------------------------------------------

    def visit_identifier(self, node, scope):
        if scope.resolve(node.get("name")) is _UNDEFINED:
            self.report(node, f"undefined variable '{node.get('name')}'")

    def visit_matrix_literal(self, node, scope):
        for row in node.get("rows"):
            for item in row:
                self.visit(item, scope)

    def visit_lambda(self, node, scope):
        self.analyze_function(node, scope)

    def visit_unary(self, node, scope):
        self.visit(node.get("expression"), scope)

    def visit_logical(self, node, scope):
        self.visit(node.get("left"), scope)
        self.visit(node.get("right"), scope)

    def visit_binary(self, node, scope):
        self.visit(node.get("left"), scope)
        self.visit(node.get("right"), scope)
        self.check_matmul_shape(node)

    def visit_range(self, node, scope):
        self.visit(node.get("start"), scope)
        if node.get("step") is not None:
            self.visit(node.get("step"), scope)
        self.visit(node.get("end"), scope)

    def visit_transpose(self, node, scope):
        self.visit(node.get("expression"), scope)

    def visit_index(self, node, scope):
        self.visit(node.get("target"), scope)
        for item in node.get("indices"):
            if item.type == NodeType.SLICE:
                if item.get("start") is not None:
                    self.visit(item.get("start"), scope)
                if item.get("end") is not None:
                    self.visit(item.get("end"), scope)
            else:
                self.visit(item, scope)

    def visit_call(self, node, scope):
        callee = node.get("callee")
        for arg in node.get("args"):
            self.visit(arg, scope)
        if callee.type == NodeType.IDENTIFIER:
            info = scope.resolve(callee.get("name"))
            if info is _UNDEFINED:
                self.report(callee, f"undefined variable '{callee.get('name')}'")
                return
            if isinstance(info, FunctionInfo) and info.arity is not None:
                if len(node.get("args")) != info.arity:
                    self.report(
                        node,
                        f"'{callee.get('name')}' expects {info.arity} argument(s), "
                        f"got {len(node.get('args'))}",
                    )
        else:
            self.visit(callee, scope)

    # -- static shape check ---------------------------------------------

    def matrix_shape(self, node):
        """Return (rows, cols) if node is a literal 2-D matrix, else None."""
        if node.type != NodeType.MATRIX_LITERAL:
            return None
        rows = node.get("rows")
        if len(rows) < 1:
            return None
        widths = {len(r) for r in rows}
        if len(widths) != 1:
            return None
        width = widths.pop()
        if len(rows) > 1 and width >= 1:
            return (len(rows), width)
        return None

    def check_matmul_shape(self, node):
        from .token import TokenType

        if node.get("op") != TokenType.MUL:
            return
        left = self.matrix_shape(node.get("left"))
        right = self.matrix_shape(node.get("right"))
        if left and right and left[1] != right[0]:
            self.report(
                node,
                f"matrix multiplication shape mismatch: "
                f"{left[0]}x{left[1]} * {right[0]}x{right[1]}",
            )


def analyze(program):
    return SemanticAnalyzer().analyze(program)
