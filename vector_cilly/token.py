from enum import Enum, auto


class TokenType(Enum):
    EOF = auto()
    NEWLINE = auto()

    NUMBER = auto()
    STRING = auto()
    IDENTIFIER = auto()

    COMMA = auto()
    SEMICOLON = auto()
    LPAREN = auto()
    RPAREN = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    LBRACE = auto()
    RBRACE = auto()
    COLON = auto()
    APOSTROPHE = auto()

    ASSIGN = auto()
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    POW = auto()
    ELEM_MUL = auto()
    ELEM_DIV = auto()
    ELEM_POW = auto()

    EQ = auto()
    NE = auto()
    LT = auto()
    LTE = auto()
    GT = auto()
    GTE = auto()

    LET = auto()
    VAR = auto()
    IF = auto()
    ELSE = auto()
    WHILE = auto()
    FOR = auto()
    IN = auto()
    FUNC = auto()
    RETURN = auto()
    BREAK = auto()
    CONTINUE = auto()
    TRUE = auto()
    FALSE = auto()
    AND = auto()
    OR = auto()
    NOT = auto()


KEYWORDS = {
    "let": TokenType.LET,
    "var": TokenType.VAR,
    "if": TokenType.IF,
    "else": TokenType.ELSE,
    "while": TokenType.WHILE,
    "for": TokenType.FOR,
    "in": TokenType.IN,
    "func": TokenType.FUNC,
    "fn": TokenType.FUNC,
    "def": TokenType.FUNC,
    "return": TokenType.RETURN,
    "break": TokenType.BREAK,
    "continue": TokenType.CONTINUE,
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
    "and": TokenType.AND,
    "or": TokenType.OR,
    "not": TokenType.NOT,
}


TOKEN_TEXT = {
    TokenType.EOF: "EOF",
    TokenType.NEWLINE: "newline",
    TokenType.NUMBER: "number",
    TokenType.STRING: "string",
    TokenType.IDENTIFIER: "identifier",
    TokenType.COMMA: ",",
    TokenType.SEMICOLON: ";",
    TokenType.LPAREN: "(",
    TokenType.RPAREN: ")",
    TokenType.LBRACKET: "[",
    TokenType.RBRACKET: "]",
    TokenType.LBRACE: "{",
    TokenType.RBRACE: "}",
    TokenType.COLON: ":",
    TokenType.APOSTROPHE: "'",
    TokenType.ASSIGN: "=",
    TokenType.ADD: "+",
    TokenType.SUB: "-",
    TokenType.MUL: "*",
    TokenType.DIV: "/",
    TokenType.POW: "**",
    TokenType.ELEM_MUL: ".*",
    TokenType.ELEM_DIV: "./",
    TokenType.ELEM_POW: ".^",
    TokenType.EQ: "==",
    TokenType.NE: "!=",
    TokenType.LT: "<",
    TokenType.LTE: "<=",
    TokenType.GT: ">",
    TokenType.GTE: ">=",
    TokenType.LET: "let",
    TokenType.VAR: "var",
    TokenType.IF: "if",
    TokenType.ELSE: "else",
    TokenType.WHILE: "while",
    TokenType.FOR: "for",
    TokenType.IN: "in",
    TokenType.FUNC: "func",
    TokenType.RETURN: "return",
    TokenType.BREAK: "break",
    TokenType.CONTINUE: "continue",
    TokenType.TRUE: "true",
    TokenType.FALSE: "false",
    TokenType.AND: "and",
    TokenType.OR: "or",
    TokenType.NOT: "not",
}


class Token:
    def __init__(self, token_type, value=None, line=1, column=1):
        self.type = token_type
        self.value = value
        self.line = line
        self.column = column

    def __repr__(self):
        if self.value is None:
            return f"Token({self.type.name}, line={self.line}, column={self.column})"
        return (
            f"Token({self.type.name}, {self.value!r}, "
            f"line={self.line}, column={self.column})"
        )

