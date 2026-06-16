"""Intermediate representation for Vector Cilly: a compact stack-machine bytecode.

`compile_program(ast)` lowers the AST into a `CodeObject` (a flat instruction
list plus a constant pool). Nested functions compile to their own `CodeObject`
referenced from a `MAKE_FUNCTION` instruction, so the whole program is a tree of
code objects -- the classic shape of a bytecode compiler.

Each instruction is an `Instr(op, arg)`. Jump targets are absolute instruction
indices, patched after the body is emitted. `disassemble()` renders bytecode in a
readable, objdump-like form for the CLI / web "IR" view.
"""

from .ast import NodeType
from .token import TOKEN_TEXT, TokenType


class IRError(ValueError):
    pass


class Op:
    LOAD_CONST = "LOAD_CONST"
    LOAD_NAME = "LOAD_NAME"
    STORE_NAME = "STORE_NAME"      # assign to existing-or-new (walks scopes)
    DECLARE_NAME = "DECLARE_NAME"  # let: bind in current scope
    POP = "POP"
    DUP = "DUP"
    STORE_RESULT = "STORE_RESULT"  # pop -> frame.last_value
    LOAD_RESULT = "LOAD_RESULT"    # push frame.last_value (main program result)
    BINARY = "BINARY"              # arg: TokenType
    UNARY = "UNARY"                # arg: TokenType
    BUILD_MATRIX = "BUILD_MATRIX"  # arg: tuple(row_widths)
    BUILD_RANGE = "BUILD_RANGE"    # arg: has_step (bool)
    MAKE_SLICE = "MAKE_SLICE"
    TRANSPOSE = "TRANSPOSE"
    INDEX = "INDEX"                # arg: n_indices
    STORE_INDEX = "STORE_INDEX"    # arg: n_indices
    CALL = "CALL"                  # arg: n_args
    MAKE_FUNCTION = "MAKE_FUNCTION"  # arg: CodeObject
    RETURN = "RETURN"
    JUMP = "JUMP"
    POP_JUMP_IF_FALSE = "POP_JUMP_IF_FALSE"
    JUMP_IF_FALSE_OR_POP = "JUMP_IF_FALSE_OR_POP"  # short-circuit and
    JUMP_IF_TRUE_OR_POP = "JUMP_IF_TRUE_OR_POP"    # short-circuit or
    GET_ITER = "GET_ITER"
    FOR_ITER = "FOR_ITER"          # arg: jump-past-loop target
    NOP = "NOP"


class Instr:
    __slots__ = ("op", "arg", "line")

    def __init__(self, op, arg=None, line=None):
        self.op = op
        self.arg = arg
        self.line = line


class CodeObject:
    def __init__(self, name, params=None):
        self.name = name
        self.params = params or []
        self.code = []
        self.consts = []

    def const_index(self, value):
        for i, existing in enumerate(self.consts):
            if type(existing) is type(value) and existing == value and existing is not None:
                return i
        self.consts.append(value)
        return len(self.consts) - 1

    def emit(self, op, arg=None, line=None):
        self.code.append(Instr(op, arg, line))
        return len(self.code) - 1

    def here(self):
        return len(self.code)

    def patch(self, index, target):
        self.code[index].arg = target


class Compiler:
    def __init__(self, name, params=None):
        self.code = CodeObject(name, params)
        # Stacks of pending jump indices for break/continue in nested loops.
        self.break_stack = []
        self.continue_stack = []

    # -- entry ----------------------------------------------------------

    def compile_program(self, program):
        for stmt in program.get("body"):
            self.stmt(stmt)
        self.code.emit(Op.LOAD_RESULT)
        self.code.emit(Op.RETURN)
        return self.code

    def compile_function(self, node):
        for stmt in node.get("body").get("body"):
            self.stmt(stmt)
        self.code.emit(Op.LOAD_CONST, self.code.const_index(None))
        self.code.emit(Op.RETURN)
        return self.code

    # -- statements -----------------------------------------------------

    def stmt(self, node):
        handler = getattr(self, "stmt_" + node.type.name.lower(), None)
        if handler is None:
            raise IRError(f"cannot compile statement {node.type.name}")
        handler(node)

    def stmt_expr_stmt(self, node):
        self.expr(node.get("expression"))
        self.code.emit(Op.STORE_RESULT, line=node.line)

    def stmt_assign(self, node):
        self.expr(node.get("value"))
        self.code.emit(Op.DUP)
        if node.get("declare"):
            self.code.emit(Op.DECLARE_NAME, node.get("name"), line=node.line)
        else:
            self.code.emit(Op.STORE_NAME, node.get("name"), line=node.line)
        self.code.emit(Op.STORE_RESULT)

    def stmt_index_assign(self, node):
        target = node.get("target")
        self.expr(target.get("target"))
        indices = target.get("indices")
        for item in indices:
            self.index_item(item)
        self.expr(node.get("value"))
        self.code.emit(Op.STORE_INDEX, len(indices), line=node.line)

    def stmt_block(self, node):
        for stmt in node.get("body"):
            self.stmt(stmt)

    def stmt_if(self, node):
        self.expr(node.get("condition"))
        jump_false = self.code.emit(Op.POP_JUMP_IF_FALSE, line=node.line)
        self.stmt(node.get("then_branch"))
        if node.get("else_branch") is not None:
            jump_end = self.code.emit(Op.JUMP)
            self.code.patch(jump_false, self.code.here())
            self.stmt(node.get("else_branch"))
            self.code.patch(jump_end, self.code.here())
        else:
            self.code.patch(jump_false, self.code.here())

    def stmt_while(self, node):
        start = self.code.here()
        self.expr(node.get("condition"))
        jump_exit = self.code.emit(Op.POP_JUMP_IF_FALSE, line=node.line)
        self.break_stack.append([])
        self.continue_stack.append([])
        self.stmt(node.get("body"))
        self.code.emit(Op.JUMP, start)
        exit_target = self.code.here()
        self.code.patch(jump_exit, exit_target)
        for idx in self.break_stack.pop():
            self.code.patch(idx, exit_target)
        for idx in self.continue_stack.pop():
            self.code.patch(idx, start)

    def stmt_for(self, node):
        self.expr(node.get("iterable"))
        self.code.emit(Op.GET_ITER, line=node.line)
        loop = self.code.here()
        for_iter = self.code.emit(Op.FOR_ITER)
        self.code.emit(Op.STORE_NAME, node.get("var"))
        self.break_stack.append([])
        self.continue_stack.append([])
        self.stmt(node.get("body"))
        self.code.emit(Op.JUMP, loop)
        exit_target = self.code.here()
        self.code.patch(for_iter, exit_target)
        for idx in self.break_stack.pop():
            self.code.patch(idx, exit_target)
        for idx in self.continue_stack.pop():
            self.code.patch(idx, loop)

    def stmt_break(self, node):
        if not self.break_stack:
            raise IRError("'break' outside of a loop")
        self.break_stack[-1].append(self.code.emit(Op.JUMP, line=node.line))

    def stmt_continue(self, node):
        if not self.continue_stack:
            raise IRError("'continue' outside of a loop")
        self.continue_stack[-1].append(self.code.emit(Op.JUMP, line=node.line))

    def stmt_return(self, node):
        if node.get("value") is not None:
            self.expr(node.get("value"))
        else:
            self.code.emit(Op.LOAD_CONST, self.code.const_index(None))
        self.code.emit(Op.RETURN, line=node.line)

    def stmt_function_def(self, node):
        sub = Compiler(node.get("name"), node.get("params"))
        sub.compile_function(node)
        self.code.emit(Op.MAKE_FUNCTION, sub.code, line=node.line)
        self.code.emit(Op.DECLARE_NAME, node.get("name"))

    # -- expressions ----------------------------------------------------

    def expr(self, node):
        handler = getattr(self, "expr_" + node.type.name.lower(), None)
        if handler is None:
            raise IRError(f"cannot compile expression {node.type.name}")
        handler(node)

    def expr_number(self, node):
        self.code.emit(Op.LOAD_CONST, self.code.const_index(node.get("value")), line=node.line)

    def expr_string(self, node):
        self.code.emit(Op.LOAD_CONST, self.code.const_index(node.get("value")), line=node.line)

    def expr_boolean(self, node):
        self.code.emit(Op.LOAD_CONST, self.code.const_index(node.get("value")), line=node.line)

    def expr_identifier(self, node):
        self.code.emit(Op.LOAD_NAME, node.get("name"), line=node.line)

    def expr_matrix_literal(self, node):
        widths = []
        for row in node.get("rows"):
            for item in row:
                self.expr(item)
            widths.append(len(row))
        self.code.emit(Op.BUILD_MATRIX, tuple(widths), line=node.line)

    def expr_lambda(self, node):
        sub = Compiler(None, node.get("params"))
        sub.compile_function(node)
        self.code.emit(Op.MAKE_FUNCTION, sub.code, line=node.line)

    def expr_unary(self, node):
        self.expr(node.get("expression"))
        self.code.emit(Op.UNARY, node.get("op"), line=node.line)

    def expr_logical(self, node):
        self.expr(node.get("left"))
        if node.get("op") == TokenType.AND:
            jump = self.code.emit(Op.JUMP_IF_FALSE_OR_POP, line=node.line)
        else:
            jump = self.code.emit(Op.JUMP_IF_TRUE_OR_POP, line=node.line)
        self.expr(node.get("right"))
        self.code.patch(jump, self.code.here())

    def expr_binary(self, node):
        self.expr(node.get("left"))
        self.expr(node.get("right"))
        self.code.emit(Op.BINARY, node.get("op"), line=node.line)

    def expr_range(self, node):
        self.expr(node.get("start"))
        self.expr(node.get("end"))
        has_step = node.get("step") is not None
        if has_step:
            self.expr(node.get("step"))
        self.code.emit(Op.BUILD_RANGE, has_step, line=node.line)

    def expr_transpose(self, node):
        self.expr(node.get("expression"))
        self.code.emit(Op.TRANSPOSE, line=node.line)

    def expr_index(self, node):
        self.expr(node.get("target"))
        indices = node.get("indices")
        for item in indices:
            self.index_item(item)
        self.code.emit(Op.INDEX, len(indices), line=node.line)

    def index_item(self, item):
        if item.type == NodeType.SLICE:
            if item.get("start") is not None:
                self.expr(item.get("start"))
            else:
                self.code.emit(Op.LOAD_CONST, self.code.const_index(None))
            if item.get("end") is not None:
                self.expr(item.get("end"))
            else:
                self.code.emit(Op.LOAD_CONST, self.code.const_index(None))
            self.code.emit(Op.MAKE_SLICE)
        else:
            self.expr(item)

    def expr_call(self, node):
        self.expr(node.get("callee"))
        for arg in node.get("args"):
            self.expr(arg)
        self.code.emit(Op.CALL, len(node.get("args")), line=node.line)


def compile_program(program):
    return Compiler("<main>").compile_program(program)


def disassemble(code, indent=0, seen=None):
    """Render a CodeObject (and any nested function code) as readable text."""
    if seen is None:
        seen = []
    pad = "  " * indent
    lines = [f"{pad}code <{code.name or '<lambda>'}>  params={code.params}"]
    if code.consts:
        const_repr = ", ".join(_const_text(c) for c in code.consts)
        lines.append(f"{pad}  consts: [{const_repr}]")
    nested = []
    for i, instr in enumerate(code.code):
        arg_text = _arg_text(code, instr, nested)
        line_text = f"L{instr.line}" if instr.line is not None else ""
        lines.append(f"{pad}  {i:>4}  {instr.op:<22}{arg_text:<18}{line_text}")
    for sub in nested:
        lines.append("")
        lines.append(disassemble(sub, indent + 2, seen))
    return "\n".join(lines)


def _const_text(value):
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _arg_text(code, instr, nested):
    if instr.arg is None:
        return ""
    if instr.op == Op.LOAD_CONST:
        return f"{instr.arg} ({_const_text(code.consts[instr.arg])})"
    if instr.op in (Op.BINARY, Op.UNARY):
        return TOKEN_TEXT.get(instr.arg, str(instr.arg))
    if instr.op == Op.MAKE_FUNCTION:
        nested.append(instr.arg)
        return f"<{instr.arg.name or '<lambda>'}>"
    return str(instr.arg)


