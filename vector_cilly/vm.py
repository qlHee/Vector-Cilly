"""A stack-based virtual machine that executes Vector Cilly bytecode.

This is the compiled back end: instead of walking the AST, it interprets the
flat instruction stream produced by `ir.compile_program`. It reuses the same
runtime library as the tree-walking interpreter (tensor ops, autodiff, plotting),
so both back ends share identical semantics for the common language subset.

Execution model: each function call gets a `Frame` with its own value stack and
a chain of local scopes; name lookup walks the frame's scopes, then the closure
parent chain, then the globals. This mirrors the interpreter's `Environment`.
"""

from .ir import Op, compile_program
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


class VMFunction:
    """A compiled function value: bytecode + captured closure scope."""

    def __init__(self, code, vm, closure):
        self.code = code
        self.vm = vm
        self.closure = closure
        self.name = code.name or "<lambda>"

    def __call__(self, *args):
        return self.vm.call_function(self, list(args))


class Frame:
    def __init__(self, closure=None):
        self.stack = []
        self.scopes = [{}]
        self.closure = closure
        self.last_value = None

    def declare(self, name, value):
        self.scopes[-1][name] = value

    def store(self, name, value):
        for scope in reversed(self.scopes):
            if name in scope:
                scope[name] = value
                return
        if self.closure is not None and self.closure.has(name):
            self.closure.store(name, value)
            return
        self.scopes[-1][name] = value

    def has(self, name):
        if any(name in scope for scope in self.scopes):
            return True
        return self.closure is not None and self.closure.has(name)

    def load(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name], True
        if self.closure is not None and self.closure.has(name):
            return self.closure.load(name)[0], True
        return None, False


class VectorCillyVM:
    def __init__(self):
        self.globals = self.make_globals()
        # User-defined top-level names persist across execute() calls on the same
        # VM, so the web/desktop "run program then evaluate queries" flow works.
        self.user_globals = {}

    def make_globals(self):
        return {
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
        ast = VectorCillyParser(VectorCillyLexer(source).get_all_tokens()).parse_program()
        return self.execute(ast)

    def execute(self, program):
        code = compile_program(program)
        frame = Frame(closure=None)
        # The bottom scope is the shared user-globals dict, so top-level
        # declarations made here are visible to later execute() calls.
        frame.scopes[0] = self.user_globals
        return self.run_frame(code, frame, is_main=True)

    def call_function(self, func, args):
        if len(args) != len(func.code.params):
            raise RuntimeErrorWithHint(
                f"{func.name} expects {len(func.code.params)} argument(s), got {len(args)}"
            )
        frame = Frame(closure=func.closure)
        for param, value in zip(func.code.params, args):
            frame.declare(param, value)
        return self.run_frame(func.code, frame, is_main=False)

    def fail(self, instr, message):
        if instr.line is not None:
            raise RuntimeErrorWithHint(f"runtime error at line {instr.line}: {message}")
        raise RuntimeErrorWithHint(message)

    def run_frame(self, code, frame, is_main):
        instrs = code.code
        consts = code.consts
        stack = frame.stack
        ip = 0
        n = len(instrs)
        while ip < n:
            instr = instrs[ip]
            op = instr.op

            if op == Op.LOAD_CONST:
                stack.append(consts[instr.arg])
            elif op == Op.LOAD_NAME:
                value, found = frame.load(instr.arg)
                if not found:
                    if instr.arg in self.globals:
                        value = self.globals[instr.arg]
                    else:
                        self.fail(instr, f"undefined variable {instr.arg}")
                stack.append(value)
            elif op == Op.STORE_NAME:
                frame.store(instr.arg, stack.pop())
            elif op == Op.DECLARE_NAME:
                frame.declare(instr.arg, stack.pop())
            elif op == Op.POP:
                stack.pop()
            elif op == Op.DUP:
                stack.append(stack[-1])
            elif op == Op.STORE_RESULT:
                frame.last_value = stack.pop()
            elif op == Op.LOAD_RESULT:
                stack.append(frame.last_value)
            elif op == Op.BINARY:
                right = stack.pop()
                left = stack.pop()
                stack.append(self.binary(instr, left, right))
            elif op == Op.UNARY:
                stack.append(self.unary(instr, stack.pop()))
            elif op == Op.BUILD_MATRIX:
                stack.append(self.build_matrix(instr.arg, stack))
            elif op == Op.BUILD_RANGE:
                stack.append(self.build_range(instr.arg, stack))
            elif op == Op.MAKE_SLICE:
                end = stack.pop()
                start = stack.pop()
                stack.append(self.make_slice(start, end))
            elif op == Op.TRANSPOSE:
                stack.append(transpose(stack.pop()))
            elif op == Op.INDEX:
                stack.append(self.do_index(instr, stack))
            elif op == Op.STORE_INDEX:
                self.do_store_index(instr, stack)
            elif op == Op.CALL:
                stack.append(self.do_call(instr, stack))
            elif op == Op.MAKE_FUNCTION:
                stack.append(VMFunction(instr.arg, self, frame))
            elif op == Op.RETURN:
                return stack.pop()
            elif op == Op.JUMP:
                ip = instr.arg
                continue
            elif op == Op.POP_JUMP_IF_FALSE:
                if not self.truthy(stack.pop()):
                    ip = instr.arg
                    continue
            elif op == Op.JUMP_IF_FALSE_OR_POP:
                if not self.truthy(stack[-1]):
                    ip = instr.arg
                    continue
                stack.pop()
            elif op == Op.JUMP_IF_TRUE_OR_POP:
                if self.truthy(stack[-1]):
                    ip = instr.arg
                    continue
                stack.pop()
            elif op == Op.GET_ITER:
                stack.append(iter(self.iter_items(instr, stack.pop())))
            elif op == Op.FOR_ITER:
                iterator = stack[-1]
                nxt = next(iterator, _SENTINEL)
                if nxt is _SENTINEL:
                    stack.pop()
                    ip = instr.arg
                    continue
                stack.append(nxt)
            elif op == Op.NOP:
                pass
            else:
                self.fail(instr, f"unknown opcode {op}")
            ip += 1

        return frame.last_value if is_main else None

    # -- operation helpers ----------------------------------------------

    def binary(self, instr, left, right):
        op = instr.arg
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
            self.fail(instr, str(exc).split(": ")[-1])
        self.fail(instr, f"unsupported binary operator {op}")

    def unary(self, instr, value):
        op = instr.arg
        if op == TokenType.ADD:
            return value
        if op == TokenType.SUB:
            return tensor_mul(-1, value)
        if op == TokenType.NOT:
            return not self.truthy(value)
        self.fail(instr, f"unsupported unary operator {op}")

    def build_matrix(self, widths, stack):
        total = sum(widths)
        flat = stack[-total:] if total else []
        if total:
            del stack[-total:]
        rows = []
        pos = 0
        for w in widths:
            rows.append(flat[pos:pos + w])
            pos += w
        return tensor_from_literal(rows)

    def build_range(self, has_step, stack):
        if has_step:
            step = stack.pop()
            end = stack.pop()
            start = stack.pop()
            return arange(start, end, step)
        end = stack.pop()
        start = stack.pop()
        return arange(start, end)

    def make_slice(self, start, end):
        return slice(
            None if start is None else int(raw_number(start)),
            None if end is None else int(raw_number(end)),
            None,
        )

    def do_index(self, instr, stack):
        indices = stack[-instr.arg:]
        del stack[-instr.arg:]
        target = stack.pop()
        try:
            return index_value(target, indices)
        except (IndexError, KeyError):
            self.fail(instr, "index out of range")

    def do_store_index(self, instr, stack):
        value = stack.pop()
        indices = stack[-instr.arg:]
        del stack[-instr.arg:]
        container = stack.pop()
        if not isinstance(container, Tensor):
            self.fail(instr, "indexed assignment expects a vector/matrix target")
        data = container.data
        for index in indices[:-1]:
            data = data[int(raw_number(index))]
        last = indices[-1]
        if isinstance(last, slice):
            self.fail(instr, "slice assignment is not supported")
        data[int(raw_number(last))] = value

    def do_call(self, instr, stack):
        args = stack[-instr.arg:] if instr.arg else []
        if instr.arg:
            del stack[-instr.arg:]
        func = stack.pop()
        if not callable(func):
            self.fail(instr, f"{format_value(func)} is not callable")
        try:
            return func(*args)
        except RuntimeErrorWithHint:
            raise
        except TypeError as exc:
            self.fail(instr, str(exc))

    def iter_items(self, instr, iterable):
        if isinstance(iterable, Tensor):
            if iterable.rank() == 1:
                return list(iterable.data)
            return [Tensor(row) if isinstance(row, list) else row for row in iterable.data]
        if isinstance(iterable, (list, str)):
            return list(iterable)
        self.fail(instr, "for-loop expects a vector, matrix or string")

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


_SENTINEL = object()
