"""AST-level optimization passes for Vector Cilly.

Two classic compiler optimizations, run as source-to-source AST rewrites:

  * Constant folding -- evaluate constant sub-expressions at compile time, e.g.
    `2 + 3 * 4` collapses to the literal `14`, and `not false` to `true`. Folding
    is restricted to scalar arithmetic / boolean / comparison ops on literals so
    it can never change runtime semantics (no tensor or function calls touched).

  * Dead code elimination -- drop statements that can never run: anything after a
    `return`/`break`/`continue` in a block, and the unreachable branch of an `if`
    whose condition folded to a constant.

`optimize(program)` returns `(new_program, stats)` where `stats` records how many
nodes each pass folded / removed, so the change is observable (the CLI prints it).
"""

from .ast import AstNode, NodeType
from .token import TokenType


class Stats:
    def __init__(self):
        self.folded = 0
        self.removed = 0

    def as_dict(self):
        return {"constant_folds": self.folded, "dead_statements_removed": self.removed}

    def __repr__(self):
        return f"folded={self.folded}, removed={self.removed}"


ARITH = {
    TokenType.ADD: lambda a, b: a + b,
    TokenType.SUB: lambda a, b: a - b,
    TokenType.MUL: lambda a, b: a * b,
    TokenType.DIV: lambda a, b: a / b,
    TokenType.POW: lambda a, b: a ** b,
}

COMPARE = {
    TokenType.EQ: lambda a, b: a == b,
    TokenType.NE: lambda a, b: a != b,
    TokenType.LT: lambda a, b: a < b,
    TokenType.LTE: lambda a, b: a <= b,
    TokenType.GT: lambda a, b: a > b,
    TokenType.GTE: lambda a, b: a >= b,
}


class Optimizer:
    def __init__(self):
        self.stats = Stats()

    # -- helpers --------------------------------------------------------

    def is_number(self, node):
        return node.type == NodeType.NUMBER

    def is_bool(self, node):
        return node.type == NodeType.BOOLEAN

    def number(self, value, ref):
        return AstNode(NodeType.NUMBER, line=ref.line, column=ref.column, value=value)

    def boolean(self, value, ref):
        return AstNode(NodeType.BOOLEAN, line=ref.line, column=ref.column, value=value)

    def terminates(self, node):
        """True if the statement always exits the enclosing block early."""
        return node.type in (NodeType.RETURN, NodeType.BREAK, NodeType.CONTINUE)

    # -- expression folding ---------------------------------------------

    def fold_expr(self, node):
        if not isinstance(node, AstNode):
            return node

        if node.type == NodeType.BINARY:
            left = self.fold_expr(node.get("left"))
            right = self.fold_expr(node.get("right"))
            node.props["left"] = left
            node.props["right"] = right
            op = node.get("op")
            if self.is_number(left) and self.is_number(right):
                if op in ARITH:
                    try:
                        result = ARITH[op](left.get("value"), right.get("value"))
                    except ZeroDivisionError:
                        return node
                    self.stats.folded += 1
                    return self.number(self.normalize(result), node)
                if op in COMPARE:
                    self.stats.folded += 1
                    return self.boolean(bool(COMPARE[op](left.get("value"), right.get("value"))), node)
            return node

        if node.type == NodeType.UNARY:
            expr = self.fold_expr(node.get("expression"))
            node.props["expression"] = expr
            op = node.get("op")
            if op == TokenType.SUB and self.is_number(expr):
                self.stats.folded += 1
                return self.number(self.normalize(-expr.get("value")), node)
            if op == TokenType.ADD and self.is_number(expr):
                self.stats.folded += 1
                return expr
            if op == TokenType.NOT and self.is_bool(expr):
                self.stats.folded += 1
                return self.boolean(not expr.get("value"), node)
            return node

        if node.type == NodeType.LOGICAL:
            node.props["left"] = self.fold_expr(node.get("left"))
            node.props["right"] = self.fold_expr(node.get("right"))
            return node

        if node.type == NodeType.RANGE:
            node.props["start"] = self.fold_expr(node.get("start"))
            if node.get("step") is not None:
                node.props["step"] = self.fold_expr(node.get("step"))
            node.props["end"] = self.fold_expr(node.get("end"))
            return node

        if node.type == NodeType.TRANSPOSE:
            node.props["expression"] = self.fold_expr(node.get("expression"))
            return node

        if node.type == NodeType.MATRIX_LITERAL:
            node.props["rows"] = [[self.fold_expr(x) for x in row] for row in node.get("rows")]
            return node

        if node.type == NodeType.CALL:
            node.props["callee"] = self.fold_expr(node.get("callee"))
            node.props["args"] = [self.fold_expr(a) for a in node.get("args")]
            return node

        if node.type == NodeType.INDEX:
            node.props["target"] = self.fold_expr(node.get("target"))
            node.props["indices"] = [self.fold_index(i) for i in node.get("indices")]
            return node

        if node.type == NodeType.LAMBDA:
            self.optimize_body(node.get("body"))
            return node

        return node

    def fold_index(self, item):
        if isinstance(item, AstNode) and item.type == NodeType.SLICE:
            if item.get("start") is not None:
                item.props["start"] = self.fold_expr(item.get("start"))
            if item.get("end") is not None:
                item.props["end"] = self.fold_expr(item.get("end"))
            return item
        return self.fold_expr(item)

    def normalize(self, value):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    # -- statement / block rewriting ------------------------------------

    def optimize_body(self, block_node):
        block_node.props["body"] = self.optimize_statements(block_node.get("body"))
        return block_node

    def optimize_statements(self, statements):
        result = []
        for stmt in statements:
            new_stmt = self.optimize_stmt(stmt)
            if isinstance(new_stmt, list):
                result.extend(new_stmt)
                continue
            result.append(new_stmt)
            if self.terminates(new_stmt):
                # Everything after an unconditional exit is dead.
                dropped = len(statements) - statements.index(stmt) - 1
                if dropped > 0:
                    self.stats.removed += dropped
                break
        return result

    def optimize_stmt(self, node):
        if node.type in (NodeType.EXPR_STMT,):
            node.props["expression"] = self.fold_expr(node.get("expression"))
            return node
        if node.type == NodeType.ASSIGN:
            node.props["value"] = self.fold_expr(node.get("value"))
            return node
        if node.type == NodeType.INDEX_ASSIGN:
            node.props["target"] = self.fold_expr(node.get("target"))
            node.props["value"] = self.fold_expr(node.get("value"))
            return node
        if node.type == NodeType.RETURN:
            if node.get("value") is not None:
                node.props["value"] = self.fold_expr(node.get("value"))
            return node
        if node.type == NodeType.BLOCK:
            return self.optimize_body(node)
        if node.type == NodeType.IF:
            return self.optimize_if(node)
        if node.type == NodeType.WHILE:
            node.props["condition"] = self.fold_expr(node.get("condition"))
            node.props["body"] = self.optimize_stmt(node.get("body"))
            return node
        if node.type == NodeType.FOR:
            node.props["iterable"] = self.fold_expr(node.get("iterable"))
            node.props["body"] = self.optimize_stmt(node.get("body"))
            return node
        if node.type == NodeType.FUNCTION_DEF:
            self.optimize_body(node.get("body"))
            return node
        return node

    def optimize_if(self, node):
        condition = self.fold_expr(node.get("condition"))
        node.props["condition"] = condition
        then_branch = self.optimize_stmt(node.get("then_branch"))
        node.props["then_branch"] = then_branch
        else_branch = node.get("else_branch")
        if else_branch is not None:
            else_branch = self.optimize_stmt(else_branch)
            node.props["else_branch"] = else_branch

        # Prune branches when the condition is a known constant.
        const = self.const_truth(condition)
        if const is True:
            self.stats.removed += 1
            return then_branch
        if const is False:
            self.stats.removed += 1
            return else_branch if else_branch is not None else AstNode(
                NodeType.BLOCK, line=node.line, column=node.column, body=[]
            )
        return node

    def const_truth(self, node):
        if node.type == NodeType.BOOLEAN:
            return bool(node.get("value"))
        if node.type == NodeType.NUMBER:
            return node.get("value") != 0
        return None


def optimize(program):
    opt = Optimizer()
    program.props["body"] = opt.optimize_statements(program.get("body"))
    return program, opt.stats
