import argparse
import os
import sys

# The project directory itself is the import root, so the actual folder name
# (final_task or anything it gets renamed to) never matters.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from vector_cilly.ast import dump_ast
from vector_cilly.interpreter import VectorCillyInterpreter
from vector_cilly.ir import compile_program, disassemble
from vector_cilly.lexer import VectorCillyLexer
from vector_cilly.optimizer import optimize
from vector_cilly.parser import VectorCillyParser
from vector_cilly.runtime import RuntimeErrorWithHint, format_value
from vector_cilly.semantic import SemanticError, analyze
from vector_cilly.vm import VectorCillyVM


def parse_source(source):
    tokens = VectorCillyLexer(source).get_all_tokens()
    return VectorCillyParser(tokens).parse_program()


def build_pipeline(source, args):
    """Run the front-end (lex -> parse -> [semantic] -> [optimize]) and return AST."""
    if args.tokens:
        print("===== tokens =====")
        for token in VectorCillyLexer(source).get_all_tokens():
            print(token)

    ast = parse_source(source)

    if not args.no_check:
        analyze(ast)

    if not args.no_opt:
        ast, stats = optimize(ast)
        if args.stats:
            print(f"===== optimizer ===== {stats}")

    if args.ast:
        print("===== ast =====")
        print(dump_ast(ast))

    if args.ir:
        print("===== ir (bytecode) =====")
        print(disassemble(compile_program(ast)))

    return ast


def run_file(path, args):
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    ast = build_pipeline(source, args)
    if args.vm:
        result = VectorCillyVM().execute(ast)
    else:
        result = VectorCillyInterpreter().eval(ast)
    if result is not None:
        print("=>", format_value(result))


def repl(args):
    print("Vector Cilly REPL. Enter code; a blank line runs the buffer.")
    print("Type 'exit' or Ctrl-D to quit.")
    backend = VectorCillyInterpreter()
    buffer = []
    while True:
        try:
            line = input("... " if buffer else ">>> ")
        except EOFError:
            print()
            break
        if not buffer and line.strip() in ("exit", "quit"):
            break
        if line.strip() != "":
            buffer.append(line)
            continue
        if not buffer:
            continue
        source = "\n".join(buffer)
        buffer = []
        try:
            ast = parse_source(source)
            if not args.no_check:
                analyze(ast)
            if not args.no_opt:
                ast, _ = optimize(ast)
            result = backend.eval(ast)
            if result is not None:
                print(format_value(result))
        except (RuntimeErrorWithHint, SemanticError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Run Vector Cilly programs.")
    parser.add_argument("file", nargs="?", help="source file (omit to start the REPL)")
    parser.add_argument("--tokens", action="store_true", help="print lexer tokens")
    parser.add_argument("--ast", action="store_true", help="print the AST")
    parser.add_argument("--ir", action="store_true", help="print the IR / bytecode")
    parser.add_argument("--vm", action="store_true", help="execute on the bytecode VM")
    parser.add_argument("--no-check", action="store_true", help="skip semantic analysis")
    parser.add_argument("--no-opt", action="store_true", help="skip optimization passes")
    parser.add_argument("--stats", action="store_true", help="print optimizer statistics")
    parser.add_argument("--repl", action="store_true", help="start the interactive REPL")
    args = parser.parse_args()

    if args.repl or not args.file:
        repl(args)
        return
    run_file(args.file, args)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeErrorWithHint, SemanticError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise
