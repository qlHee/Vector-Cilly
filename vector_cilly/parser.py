from .ast import AstNode, NodeType
from .token import TOKEN_TEXT, TokenType


class ParserError(ValueError):
    pass


class TokenStream:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset=0):
        index = self.pos + offset
        if index >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[index]

    def next(self):
        token = self.peek()
        self.pos += 1
        return token


class VectorCillyParser:
    def __init__(self, tokens):
        self.reader = TokenStream(tokens)

    def error(self, message):
        tok = self.reader.peek()
        raise ParserError(f"parser error at {tok.line}:{tok.column}: {message}")

    def peek(self, offset=0):
        return self.reader.peek(offset).type

    def pos(self):
        tok = self.reader.peek()
        return tok.line, tok.column

    def next(self):
        return self.reader.next()

    def match(self, *token_types):
        tok = self.reader.peek()
        if tok.type not in token_types:
            names = ", ".join(TOKEN_TEXT[t] for t in token_types)
            self.error(f"expect {names}, got {TOKEN_TEXT.get(tok.type, tok.type.name)}")
        return self.reader.next()

    def skip_separators(self):
        while self.peek() in (TokenType.NEWLINE, TokenType.SEMICOLON):
            self.next()

    def parse_program(self):
        body = []
        self.skip_separators()
        while self.peek() != TokenType.EOF:
            body.append(self.parse_statement())
            self.skip_separators()
        return AstNode(NodeType.PROGRAM, body=body)

    def parse_statement(self):
        line, column = self.pos()
        if self.peek() == TokenType.LBRACE:
            return self.parse_block()
        if self.peek() == TokenType.IF:
            return self.parse_if()
        if self.peek() == TokenType.WHILE:
            return self.parse_while()
        if self.peek() == TokenType.FOR:
            return self.parse_for()
        if self.peek() == TokenType.FUNC:
            return self.parse_function_def()
        if self.peek() == TokenType.RETURN:
            self.next()
            value = None
            if self.peek() not in (
                TokenType.NEWLINE,
                TokenType.SEMICOLON,
                TokenType.RBRACE,
                TokenType.EOF,
            ):
                value = self.parse_expression()
            return AstNode(NodeType.RETURN, line=line, column=column, value=value)
        if self.peek() == TokenType.BREAK:
            self.next()
            return AstNode(NodeType.BREAK, line=line, column=column)
        if self.peek() == TokenType.CONTINUE:
            self.next()
            return AstNode(NodeType.CONTINUE, line=line, column=column)
        if self.peek() in (TokenType.LET, TokenType.VAR):
            kind = self.next().type
            name = self.match(TokenType.IDENTIFIER).value
            self.match(TokenType.ASSIGN)
            return AstNode(
                NodeType.ASSIGN,
                line=line,
                column=column,
                name=name,
                value=self.parse_expression(),
                declare=(kind == TokenType.LET),
            )
        if self.peek() == TokenType.IDENTIFIER and self.peek(1) == TokenType.ASSIGN:
            name = self.next().value
            self.match(TokenType.ASSIGN)
            return AstNode(
                NodeType.ASSIGN,
                line=line,
                column=column,
                name=name,
                value=self.parse_expression(),
                declare=False,
            )
        # Could be plain expression, or indexed assignment "A[i] = expr".
        expr = self.parse_expression()
        if self.peek() == TokenType.ASSIGN and expr.type == NodeType.INDEX:
            self.next()
            return AstNode(
                NodeType.INDEX_ASSIGN,
                line=line,
                column=column,
                target=expr,
                value=self.parse_expression(),
            )
        return AstNode(NodeType.EXPR_STMT, line=line, column=column, expression=expr)

    def parse_block(self):
        line, column = self.pos()
        self.match(TokenType.LBRACE)
        body = []
        self.skip_separators()
        while self.peek() != TokenType.RBRACE:
            if self.peek() == TokenType.EOF:
                self.error("unterminated block")
            body.append(self.parse_statement())
            self.skip_separators()
        self.match(TokenType.RBRACE)
        return AstNode(NodeType.BLOCK, line=line, column=column, body=body)

    def parse_if(self):
        line, column = self.pos()
        self.match(TokenType.IF)
        self.match(TokenType.LPAREN)
        condition = self.parse_expression()
        self.match(TokenType.RPAREN)
        then_branch = self.parse_statement()
        else_branch = None
        self.skip_separators()
        if self.peek() == TokenType.ELSE:
            self.next()
            else_branch = self.parse_statement()
        return AstNode(
            NodeType.IF,
            line=line,
            column=column,
            condition=condition,
            then_branch=then_branch,
            else_branch=else_branch,
        )

    def parse_while(self):
        line, column = self.pos()
        self.match(TokenType.WHILE)
        self.match(TokenType.LPAREN)
        condition = self.parse_expression()
        self.match(TokenType.RPAREN)
        body = self.parse_statement()
        return AstNode(
            NodeType.WHILE, line=line, column=column, condition=condition, body=body
        )

    def parse_for(self):
        line, column = self.pos()
        self.match(TokenType.FOR)
        self.match(TokenType.LPAREN)
        var = self.match(TokenType.IDENTIFIER).value
        self.match(TokenType.IN)
        iterable = self.parse_expression()
        self.match(TokenType.RPAREN)
        body = self.parse_statement()
        return AstNode(
            NodeType.FOR,
            line=line,
            column=column,
            var=var,
            iterable=iterable,
            body=body,
        )

    def parse_function_def(self):
        line, column = self.pos()
        self.match(TokenType.FUNC)
        name = self.match(TokenType.IDENTIFIER).value
        params = self.parse_params()
        body = self.parse_block()
        return AstNode(
            NodeType.FUNCTION_DEF,
            line=line,
            column=column,
            name=name,
            params=params,
            body=body,
        )

    def parse_params(self):
        self.match(TokenType.LPAREN)
        params = []
        if self.peek() != TokenType.RPAREN:
            while True:
                params.append(self.match(TokenType.IDENTIFIER).value)
                if self.peek() == TokenType.COMMA:
                    self.next()
                    continue
                break
        self.match(TokenType.RPAREN)
        return params

    def parse_expression(self):
        return self.parse_range()

    def parse_range(self):
        start = self.parse_logical_or()
        if self.peek() != TokenType.COLON:
            return start
        line, column = self.pos()
        self.match(TokenType.COLON)
        middle = self.parse_logical_or()
        if self.peek() == TokenType.COLON:
            self.match(TokenType.COLON)
            end = self.parse_logical_or()
            return AstNode(
                NodeType.RANGE, line=line, column=column, start=start, step=middle, end=end
            )
        return AstNode(
            NodeType.RANGE, line=line, column=column, start=start, step=None, end=middle
        )

    def parse_logical_or(self):
        left = self.parse_logical_and()
        while self.peek() == TokenType.OR:
            line, column = self.pos()
            self.next()
            right = self.parse_logical_and()
            left = AstNode(
                NodeType.LOGICAL, line=line, column=column, op=TokenType.OR, left=left, right=right
            )
        return left

    def parse_logical_and(self):
        left = self.parse_comparison()
        while self.peek() == TokenType.AND:
            line, column = self.pos()
            self.next()
            right = self.parse_comparison()
            left = AstNode(
                NodeType.LOGICAL, line=line, column=column, op=TokenType.AND, left=left, right=right
            )
        return left

    def parse_comparison(self):
        left = self.parse_additive()
        while self.peek() in (
            TokenType.EQ,
            TokenType.NE,
            TokenType.LT,
            TokenType.LTE,
            TokenType.GT,
            TokenType.GTE,
        ):
            line, column = self.pos()
            op = self.next().type
            right = self.parse_additive()
            left = AstNode(
                NodeType.BINARY, line=line, column=column, op=op, left=left, right=right
            )
        return left

    def parse_additive(self):
        left = self.parse_multiplicative()
        while self.peek() in (TokenType.ADD, TokenType.SUB):
            line, column = self.pos()
            op = self.next().type
            right = self.parse_multiplicative()
            left = AstNode(
                NodeType.BINARY, line=line, column=column, op=op, left=left, right=right
            )
        return left

    def parse_multiplicative(self):
        left = self.parse_power()
        while self.peek() in (
            TokenType.MUL,
            TokenType.DIV,
            TokenType.ELEM_MUL,
            TokenType.ELEM_DIV,
        ):
            line, column = self.pos()
            op = self.next().type
            right = self.parse_power()
            left = AstNode(
                NodeType.BINARY, line=line, column=column, op=op, left=left, right=right
            )
        return left

    def parse_power(self):
        left = self.parse_unary()
        if self.peek() in (TokenType.POW, TokenType.ELEM_POW):
            line, column = self.pos()
            op = self.next().type
            right = self.parse_power()
            return AstNode(
                NodeType.BINARY, line=line, column=column, op=op, left=left, right=right
            )
        return left

    def parse_unary(self):
        if self.peek() in (TokenType.ADD, TokenType.SUB, TokenType.NOT):
            line, column = self.pos()
            op = self.next().type
            return AstNode(
                NodeType.UNARY, line=line, column=column, op=op, expression=self.parse_unary()
            )
        return self.parse_postfix()

    def parse_postfix(self):
        expr = self.parse_primary()
        while True:
            line, column = self.pos()
            if self.peek() == TokenType.APOSTROPHE:
                self.next()
                expr = AstNode(NodeType.TRANSPOSE, line=line, column=column, expression=expr)
            elif self.peek() == TokenType.LBRACKET:
                indices = self.parse_indices()
                expr = AstNode(NodeType.INDEX, line=line, column=column, target=expr, indices=indices)
            elif self.peek() == TokenType.LPAREN:
                args = self.parse_call_args()
                expr = AstNode(NodeType.CALL, line=line, column=column, callee=expr, args=args)
            else:
                break
        return expr

    def parse_indices(self):
        self.match(TokenType.LBRACKET)
        indices = []
        if self.peek() != TokenType.RBRACKET:
            while True:
                indices.append(self.parse_index_item())
                if self.peek() == TokenType.COMMA:
                    self.next()
                    continue
                break
        self.match(TokenType.RBRACKET)
        return indices

    def parse_index_item(self):
        line, column = self.pos()
        if self.peek() == TokenType.COLON:
            self.next()
            return AstNode(NodeType.SLICE, line=line, column=column, start=None, end=None, step=None)
        start = self.parse_logical_or()
        if self.peek() != TokenType.COLON:
            return start
        self.next()
        end = (
            None
            if self.peek() in (TokenType.COMMA, TokenType.RBRACKET)
            else self.parse_logical_or()
        )
        return AstNode(NodeType.SLICE, line=line, column=column, start=start, end=end, step=None)

    def parse_primary(self):
        line, column = self.pos()
        if self.peek() == TokenType.NUMBER:
            return AstNode(NodeType.NUMBER, line=line, column=column, value=self.next().value)
        if self.peek() == TokenType.STRING:
            return AstNode(NodeType.STRING, line=line, column=column, value=self.next().value)
        if self.peek() == TokenType.TRUE:
            self.next()
            return AstNode(NodeType.BOOLEAN, line=line, column=column, value=True)
        if self.peek() == TokenType.FALSE:
            self.next()
            return AstNode(NodeType.BOOLEAN, line=line, column=column, value=False)
        if self.peek() == TokenType.FUNC:
            return self.parse_lambda()
        if self.peek() == TokenType.IDENTIFIER:
            name = self.next().value
            return AstNode(NodeType.IDENTIFIER, line=line, column=column, name=name)
        if self.peek() == TokenType.LPAREN:
            self.next()
            expr = self.parse_expression()
            self.match(TokenType.RPAREN)
            return expr
        if self.peek() == TokenType.LBRACKET:
            return self.parse_matrix_literal()
        self.error("expect expression")

    def parse_lambda(self):
        line, column = self.pos()
        self.match(TokenType.FUNC)
        params = self.parse_params()
        body = self.parse_block()
        return AstNode(NodeType.LAMBDA, line=line, column=column, params=params, body=body)

    def parse_call_args(self):
        self.match(TokenType.LPAREN)
        args = []
        if self.peek() != TokenType.RPAREN:
            while True:
                args.append(self.parse_expression())
                if self.peek() == TokenType.COMMA:
                    self.next()
                    continue
                break
        self.match(TokenType.RPAREN)
        return args

    def parse_matrix_literal(self):
        line, column = self.pos()
        self.match(TokenType.LBRACKET)
        rows = []
        current = []
        while self.peek() != TokenType.RBRACKET:
            if self.peek() == TokenType.NEWLINE:
                self.next()
                continue
            if self.peek() == TokenType.SEMICOLON:
                self.next()
                rows.append(current)
                current = []
                continue
            current.append(self.parse_expression())
            if self.peek() == TokenType.COMMA:
                self.next()
        if current or not rows:
            rows.append(current)
        self.match(TokenType.RBRACKET)
        return AstNode(NodeType.MATRIX_LITERAL, line=line, column=column, rows=rows)
