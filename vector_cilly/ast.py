from enum import Enum, auto


class NodeType(Enum):
    PROGRAM = auto()
    ASSIGN = auto()
    INDEX_ASSIGN = auto()
    EXPR_STMT = auto()
    BLOCK = auto()
    IF = auto()
    WHILE = auto()
    FOR = auto()
    FUNCTION_DEF = auto()
    RETURN = auto()
    BREAK = auto()
    CONTINUE = auto()

    NUMBER = auto()
    STRING = auto()
    BOOLEAN = auto()
    IDENTIFIER = auto()
    MATRIX_LITERAL = auto()
    LAMBDA = auto()
    CALL = auto()
    UNARY = auto()
    LOGICAL = auto()
    BINARY = auto()
    RANGE = auto()
    TRANSPOSE = auto()
    INDEX = auto()
    SLICE = auto()


class AstNode:
    def __init__(self, node_type, line=None, column=None, **props):
        self.type = node_type
        self.line = line
        self.column = column
        self.props = props

    def get(self, name, default=None):
        return self.props.get(name, default)

    def at(self, line, column):
        self.line = line
        self.column = column
        return self

    def __repr__(self):
        return f"AstNode({self.type.name}, {self.props!r})"


def dump_ast(node, indent=0):
    pad = "  " * indent
    if isinstance(node, list):
        return "\n".join(dump_ast(item, indent) for item in node)
    if not isinstance(node, AstNode):
        return pad + repr(node)

    lines = [pad + node.type.name]
    for key, value in node.props.items():
        if isinstance(value, AstNode):
            lines.append(pad + f"  {key}:")
            lines.append(dump_ast(value, indent + 2))
        elif isinstance(value, list):
            lines.append(pad + f"  {key}:")
            for item in value:
                lines.append(dump_ast(item, indent + 2))
        else:
            lines.append(pad + f"  {key}: {value!r}")
    return "\n".join(lines)

