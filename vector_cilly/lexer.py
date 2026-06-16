from .token import KEYWORDS, Token, TokenType


class LexerError(ValueError):
    pass


def is_digit(ch):
    return "0" <= ch <= "9"


def is_alpha(ch):
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"


def is_id_part(ch):
    return is_alpha(ch) or is_digit(ch)


class VectorCillyLexer:
    EOF_CHAR = "\0"

    def __init__(self, source):
        self.source = source
        self.pos = 0
        self.line = 1
        self.column = 1

    def error(self, message):
        raise LexerError(f"lexer error at {self.line}:{self.column}: {message}")

    def peek(self, offset=0):
        index = self.pos + offset
        if index >= len(self.source):
            return self.EOF_CHAR
        return self.source[index]

    def next(self):
        ch = self.peek()
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return ch

    def make(self, token_type, value=None, line=None, column=None):
        return Token(token_type, value, line or self.line, column or self.column)

    def skip_spaces_and_comments(self):
        while True:
            if self.peek() in (" ", "\t", "\r"):
                self.next()
                continue
            if self.peek() == "/" and self.peek(1) == "/":
                while self.peek() not in ("\n", self.EOF_CHAR):
                    self.next()
                continue
            if self.peek() == "/" and self.peek(1) == "*":
                self.next()
                self.next()
                while not (self.peek() == "*" and self.peek(1) == "/"):
                    if self.peek() == self.EOF_CHAR:
                        self.error("unterminated block comment")
                    self.next()
                self.next()
                self.next()
                continue
            break

    def number(self):
        line, column = self.line, self.column
        text = ""
        while is_digit(self.peek()):
            text += self.next()
        if self.peek() == "." and is_digit(self.peek(1)):
            text += self.next()
            while is_digit(self.peek()):
                text += self.next()
        if self.peek() in ("e", "E"):
            text += self.next()
            if self.peek() in ("+", "-"):
                text += self.next()
            if not is_digit(self.peek()):
                self.error("bad exponent")
            while is_digit(self.peek()):
                text += self.next()
        value = float(text)
        if value.is_integer() and "." not in text and "e" not in text.lower():
            value = int(value)
        return self.make(TokenType.NUMBER, value, line, column)

    def string(self):
        line, column = self.line, self.column
        self.next()
        text = ""
        while self.peek() != '"':
            if self.peek() == self.EOF_CHAR or self.peek() == "\n":
                self.error("unterminated string literal")
            if self.peek() == "\\":
                self.next()
                esc = self.next()
                text += {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(esc, esc)
            else:
                text += self.next()
        self.next()
        return self.make(TokenType.STRING, text, line, column)

    def identifier(self):
        line, column = self.line, self.column
        text = ""
        while is_id_part(self.peek()):
            text += self.next()
        return self.make(KEYWORDS.get(text, TokenType.IDENTIFIER), text, line, column)

    def operator(self):
        line, column = self.line, self.column
        ch = self.next()

        two = ch + self.peek()
        if two == ".*":
            self.next()
            return self.make(TokenType.ELEM_MUL, None, line, column)
        if two == "./":
            self.next()
            return self.make(TokenType.ELEM_DIV, None, line, column)
        if two == ".^":
            self.next()
            return self.make(TokenType.ELEM_POW, None, line, column)
        if two == "**":
            self.next()
            return self.make(TokenType.POW, None, line, column)
        if two == "==":
            self.next()
            return self.make(TokenType.EQ, None, line, column)
        if two == "!=":
            self.next()
            return self.make(TokenType.NE, None, line, column)
        if two == "<=":
            self.next()
            return self.make(TokenType.LTE, None, line, column)
        if two == ">=":
            self.next()
            return self.make(TokenType.GTE, None, line, column)
        if two == "&&":
            self.next()
            return self.make(TokenType.AND, None, line, column)
        if two == "||":
            self.next()
            return self.make(TokenType.OR, None, line, column)

        single = {
            "\n": TokenType.NEWLINE,
            ",": TokenType.COMMA,
            ";": TokenType.SEMICOLON,
            "(": TokenType.LPAREN,
            ")": TokenType.RPAREN,
            "[": TokenType.LBRACKET,
            "]": TokenType.RBRACKET,
            "{": TokenType.LBRACE,
            "}": TokenType.RBRACE,
            ":": TokenType.COLON,
            "'": TokenType.APOSTROPHE,
            "=": TokenType.ASSIGN,
            "+": TokenType.ADD,
            "-": TokenType.SUB,
            "*": TokenType.MUL,
            "/": TokenType.DIV,
            "^": TokenType.POW,
            "<": TokenType.LT,
            ">": TokenType.GT,
            "!": TokenType.NOT,
        }
        if ch in single:
            return self.make(single[ch], None, line, column)
        self.error(f"unknown character {ch!r}")

    def get_all_tokens(self):
        tokens = []
        while True:
            self.skip_spaces_and_comments()
            ch = self.peek()
            if ch == self.EOF_CHAR:
                tokens.append(self.make(TokenType.EOF))
                return tokens
            if is_digit(ch):
                tokens.append(self.number())
            elif ch == '"':
                tokens.append(self.string())
            elif is_alpha(ch):
                tokens.append(self.identifier())
            else:
                tokens.append(self.operator())

