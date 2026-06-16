from .ast import AstNode, NodeType
from .lexer import VectorCillyLexer
from .parser import VectorCillyParser
from .runtime import (
    RuntimeErrorWithHint,
    Tensor,
    ad_cos,
    ad_exp,
    ad_log,
    ad_sin,
    ad_value,
    ad_variable,
    arange,
    determinant,
    dot,
    elementwise,
    eye,
    format_value,
    full,
    grad,
    imshow_svg,
    index_value,
    inverse,
    linspace,
    ones,
    permute,
    plot_svg,
    raw_number,
    reshape,
    nnz,
    tensor_add,
    tensor_div,
    tensor_from_literal,
    tensor_mul,
    tensor_pow,
    tensor_shape,
    tensor_sub,
    tensor_sum,
    to_dense,
    to_sparse,
    transpose,
    zeros,
)
from .token import TokenType


class Environment:
    def __init__(self, parent=None):
        self.scopes = [{}]
        self.parent = parent

    def enter(self):
        self.scopes.append({})

    def exit(self):
        self.scopes.pop()

    def declare(self, name, value):
        self.scopes[-1][name] = value

    def set(self, name, value):
        for scope in reversed(self.scopes):
            if name in scope:
                scope[name] = value
                return
        if self.parent is not None and self.parent.has(name):
            self.parent.set(name, value)
            return
        self.scopes[-1][name] = value

    def has(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return True
        return self.parent is not None and self.parent.has(name)

    def get(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        if self.parent is not None and self.parent.has(name):
            return self.parent.get(name)
        raise RuntimeErrorWithHint(f"undefined variable {name}")


class Function:
    """A user-defined Vector Cilly function with lexical closure."""

    def __init__(self, name, params, body, closure, interpreter):
        self.name = name or "<lambda>"
        self.params = params
        self.body = body
        self.closure = closure
        self.interpreter = interpreter

    def __call__(self, *args):
        if len(args) != len(self.params):
            raise RuntimeErrorWithHint(
                f"{self.name} expects {len(self.params)} argument(s), got {len(args)}"
            )
        local = Environment(parent=self.closure)
        for param, value in zip(self.params, args):
            local.declare(param, value)
        try:
            self.interpreter.exec_block_body(self.body.get("body"), local)
        except ReturnSignal as ret:
            return ret.value
        return None


class BreakSignal(Exception):
    pass


class ContinueSignal(Exception):
    pass


class ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value


class VectorCillyInterpreter:
    def __init__(self):
        self.env = Environment()
        self.last_result = None
        self.register_builtins()

    def register_builtins(self):
        builtins = {
            "print": self.native_print,
            "shape": tensor_shape,
            "zeros": zeros,
            "ones": ones,
            "full": full,
            "eye": eye,
            "range": arange,
            "arange": arange,
            "linspace": linspace,
            "reshape": reshape,
            "sum": tensor_sum,
            "len": self.native_len,
            "dot": dot,
            "transpose": transpose,
            "sparse": to_sparse,
            "dense": to_dense,
            "nnz": nnz,
            "inverse": inverse,
            "inv": inverse,
            "det": determinant,
            "permute": permute,
            "sin": ad_sin,
            "cos": ad_cos,
            "exp": ad_exp,
            "log": ad_log,
            "variable": ad_variable,
            "grad": grad,
            "value": ad_value,
            "plot": plot_svg,
            "imshow": imshow_svg,
        }
        for name, func in builtins.items():
            self.env.declare(name, func)

    def native_print(self, *values):
        print(" ".join(format_value(v) for v in values))
        return None

    def native_len(self, value):
        if isinstance(value, Tensor):
            return value.shape[0] if value.shape else 0
        if isinstance(value, (list, str)):
            return len(value)
        raise RuntimeErrorWithHint("len expects a vector, matrix or string")

    def run(self, source):
        lexer = VectorCillyLexer(source)
        tokens = lexer.get_all_tokens()
        parser = VectorCillyParser(tokens)
        ast = parser.parse_program()
        return self.eval(ast)

    def fail(self, node, message):
        if isinstance(node, AstNode) and node.line is not None:
            raise RuntimeErrorWithHint(f"runtime error at {node.line}:{node.column}: {message}")
        raise RuntimeErrorWithHint(message)

    def exec_block_body(self, body, env):
        previous = self.env
        self.env = env
        try:
            result = None
            for statement in body:
                result = self.eval(statement)
            return result
        finally:
            self.env = previous

    def eval(self, node):
        method = self.dispatch.get(node.type)
        if method is None:
            self.fail(node, f"unsupported AST node {node.type}")
        return method(self, node)

    # -- statements -----------------------------------------------------

    def eval_program(self, node):
        result = None
        for statement in node.get("body"):
            result = self.eval(statement)
        self.last_result = result
        return result

    def eval_block(self, node):
        self.env.enter()
        try:
            result = None
            for statement in node.get("body"):
                result = self.eval(statement)
            return result
        finally:
            self.env.exit()

    def eval_if(self, node):
        if self.truthy(self.eval(node.get("condition"))):
            return self.eval(node.get("then_branch"))
        if node.get("else_branch") is not None:
            return self.eval(node.get("else_branch"))
        return None

    def eval_while(self, node):
        result = None
        guard = 0
        while self.truthy(self.eval(node.get("condition"))):
            try:
                result = self.eval(node.get("body"))
            except BreakSignal:
                break
            except ContinueSignal:
                pass
            guard += 1
            if guard > 1000000:
                self.fail(node, "while loop exceeded 1000000 iterations")
        return result

    def eval_for(self, node):
        iterable = self.eval(node.get("iterable"))
        items = self.iter_items(node, iterable)
        result = None
        self.env.enter()
        try:
            for item in items:
                self.env.set(node.get("var"), item)
                try:
                    result = self.eval(node.get("body"))
                except BreakSignal:
                    break
                except ContinueSignal:
                    continue
        finally:
            self.env.exit()
        return result

    def iter_items(self, node, iterable):
        if isinstance(iterable, Tensor):
            if iterable.rank() == 1:
                return list(iterable.data)
            return [Tensor(row) if isinstance(row, list) else row for row in iterable.data]
        if isinstance(iterable, (list, str)):
            return list(iterable)
        self.fail(node, "for-loop expects a vector, matrix or string")

    def eval_function_def(self, node):
        func = Function(
            node.get("name"), node.get("params"), node.get("body"), self.env, self
        )
        self.env.declare(node.get("name"), func)
        return func

    def eval_return(self, node):
        value = self.eval(node.get("value")) if node.get("value") is not None else None
        raise ReturnSignal(value)

    def eval_break(self, node):
        raise BreakSignal()

    def eval_continue(self, node):
        raise ContinueSignal()

    def eval_assign(self, node):
        value = self.eval(node.get("value"))
        if node.get("declare"):
            self.env.declare(node.get("name"), value)
        else:
            self.env.set(node.get("name"), value)
        return value

    def eval_index_assign(self, node):
        target_node = node.get("target")
        container = self.eval(target_node.get("target"))
        indices = [self.eval_index_item(item) for item in target_node.get("indices")]
        value = self.eval(node.get("value"))
        if not isinstance(container, Tensor):
            self.fail(node, "indexed assignment expects a vector/matrix target")
        self.assign_into(container.data, indices, value)
        return value

    def assign_into(self, data, indices, value):
        index = indices[0]
        rest = indices[1:]
        if isinstance(index, slice):
            raise RuntimeErrorWithHint("slice assignment is not supported")
        index = int(raw_number(index))
        if rest:
            self.assign_into(data[index], rest, value)
        else:
            data[index] = value

    def eval_expr_stmt(self, node):
        return self.eval(node.get("expression"))

    # -- expressions ----------------------------------------------------

    def eval_number(self, node):
        return node.get("value")

    def eval_string(self, node):
        return node.get("value")

    def eval_boolean(self, node):
        return node.get("value")

    def eval_identifier(self, node):
        try:
            return self.env.get(node.get("name"))
        except RuntimeErrorWithHint:
            self.fail(node, f"undefined variable {node.get('name')}")

    def eval_matrix_literal(self, node):
        rows = [[self.eval(item) for item in row] for row in node.get("rows")]
        return tensor_from_literal(rows)

    def eval_lambda(self, node):
        return Function(None, node.get("params"), node.get("body"), self.env, self)

    def eval_unary(self, node):
        value = self.eval(node.get("expression"))
        op = node.get("op")
        if op == TokenType.ADD:
            return value
        if op == TokenType.SUB:
            return tensor_mul(-1, value)
        if op == TokenType.NOT:
            return not self.truthy(value)
        self.fail(node, f"unsupported unary operator {op}")

    def eval_logical(self, node):
        op = node.get("op")
        left = self.eval(node.get("left"))
        if op == TokenType.AND:
            if not self.truthy(left):
                return left
            return self.eval(node.get("right"))
        if op == TokenType.OR:
            if self.truthy(left):
                return left
            return self.eval(node.get("right"))
        self.fail(node, f"unsupported logical operator {op}")

    def eval_binary(self, node):
        op = node.get("op")
        left = self.eval(node.get("left"))
        right = self.eval(node.get("right"))
        try:
            if op == TokenType.ADD:
                return tensor_add(left, right)
            if op == TokenType.SUB:
                return tensor_sub(left, right)
            if op == TokenType.MUL:
                return tensor_mul(left, right)
            if op == TokenType.DIV:
                return tensor_div(left, right)
            if op in (TokenType.POW, TokenType.ELEM_POW):
                return tensor_pow(left, right)
            if op == TokenType.ELEM_MUL:
                return elementwise(lambda a, b: a * b, left, right)
            if op == TokenType.ELEM_DIV:
                return elementwise(lambda a, b: a / b, left, right)
            if op == TokenType.EQ:
                return self.equals(left, right)
            if op == TokenType.NE:
                return not self.equals(left, right)
            if op == TokenType.LT:
                return raw_number(left) < raw_number(right)
            if op == TokenType.LTE:
                return raw_number(left) <= raw_number(right)
            if op == TokenType.GT:
                return raw_number(left) > raw_number(right)
            if op == TokenType.GTE:
                return raw_number(left) >= raw_number(right)
        except RuntimeErrorWithHint as exc:
            self.fail(node, str(exc).split(": ")[-1])
        self.fail(node, f"unsupported binary operator {op}")

    def eval_range(self, node):
        start = self.eval(node.get("start"))
        step_node = node.get("step")
        end = self.eval(node.get("end"))
        if step_node is None:
            return arange(start, end)
        return arange(start, end, self.eval(step_node))

    def eval_transpose(self, node):
        return transpose(self.eval(node.get("expression")))

    def eval_index(self, node):
        target = self.eval(node.get("target"))
        indices = [self.eval_index_item(item) for item in node.get("indices")]
        try:
            return index_value(target, indices)
        except (IndexError, KeyError):
            self.fail(node, "index out of range")

    def eval_call(self, node):
        func = self.eval(node.get("callee"))
        args = [self.eval(arg) for arg in node.get("args")]
        if not callable(func):
            self.fail(node, f"{format_value(func)} is not callable")
        try:
            return func(*args)
        except (BreakSignal, ContinueSignal, ReturnSignal):
            raise
        except RuntimeErrorWithHint:
            raise
        except TypeError as exc:
            self.fail(node, str(exc))

    def eval_index_item(self, node):
        if isinstance(node, AstNode) and node.type == NodeType.SLICE:
            start = self.eval(node.get("start")) if node.get("start") else None
            end = self.eval(node.get("end")) if node.get("end") else None
            return slice(
                None if start is None else int(raw_number(start)),
                None if end is None else int(raw_number(end)),
                None,
            )
        return self.eval(node)

    def equals(self, left, right):
        if isinstance(left, Tensor) and isinstance(right, Tensor):
            return left.data == right.data
        if isinstance(left, Tensor) or isinstance(right, Tensor):
            return False
        return left == right

    def truthy(self, value):
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, Tensor):
            return any(self.truthy(item) for item in value.flat())
        return True


VectorCillyInterpreter.dispatch = {
    NodeType.PROGRAM: VectorCillyInterpreter.eval_program,
    NodeType.BLOCK: VectorCillyInterpreter.eval_block,
    NodeType.IF: VectorCillyInterpreter.eval_if,
    NodeType.WHILE: VectorCillyInterpreter.eval_while,
    NodeType.FOR: VectorCillyInterpreter.eval_for,
    NodeType.FUNCTION_DEF: VectorCillyInterpreter.eval_function_def,
    NodeType.RETURN: VectorCillyInterpreter.eval_return,
    NodeType.BREAK: VectorCillyInterpreter.eval_break,
    NodeType.CONTINUE: VectorCillyInterpreter.eval_continue,
    NodeType.ASSIGN: VectorCillyInterpreter.eval_assign,
    NodeType.INDEX_ASSIGN: VectorCillyInterpreter.eval_index_assign,
    NodeType.EXPR_STMT: VectorCillyInterpreter.eval_expr_stmt,
    NodeType.NUMBER: VectorCillyInterpreter.eval_number,
    NodeType.STRING: VectorCillyInterpreter.eval_string,
    NodeType.BOOLEAN: VectorCillyInterpreter.eval_boolean,
    NodeType.IDENTIFIER: VectorCillyInterpreter.eval_identifier,
    NodeType.MATRIX_LITERAL: VectorCillyInterpreter.eval_matrix_literal,
    NodeType.LAMBDA: VectorCillyInterpreter.eval_lambda,
    NodeType.UNARY: VectorCillyInterpreter.eval_unary,
    NodeType.LOGICAL: VectorCillyInterpreter.eval_logical,
    NodeType.BINARY: VectorCillyInterpreter.eval_binary,
    NodeType.RANGE: VectorCillyInterpreter.eval_range,
    NodeType.TRANSPOSE: VectorCillyInterpreter.eval_transpose,
    NodeType.INDEX: VectorCillyInterpreter.eval_index,
    NodeType.CALL: VectorCillyInterpreter.eval_call,
}
