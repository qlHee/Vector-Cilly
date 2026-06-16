import contextlib
import io
import json
import mimetypes
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

# Resolve everything relative to the project directory (the parent of web_app),
# so the actual folder name never matters even if it is renamed.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_ROOT = os.path.join(PROJECT_DIR, "web_app", "static")
EXAMPLES_ROOT = os.path.join(PROJECT_DIR, "examples")
OUTPUT_ROOT = os.path.join(PROJECT_DIR, "output")

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from vector_cilly.ast import dump_ast
from vector_cilly.interpreter import VectorCillyInterpreter
from vector_cilly.ir import compile_program, disassemble
from vector_cilly.lexer import VectorCillyLexer
from vector_cilly.optimizer import optimize
from vector_cilly.parser import VectorCillyParser
from vector_cilly.runtime import format_value
from vector_cilly.semantic import SemanticError, analyze
from vector_cilly.vm import VectorCillyVM


def ensure_dirs():
    os.makedirs(WEB_ROOT, exist_ok=True)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)


def parse_program(source):
    tokens = VectorCillyLexer(source).get_all_tokens()
    ast = VectorCillyParser(tokens).parse_program()
    return tokens, ast


def output_artifacts():
    if not os.path.isdir(OUTPUT_ROOT):
        return []
    artifacts = []
    for name in sorted(os.listdir(OUTPUT_ROOT)):
        path = os.path.join(OUTPUT_ROOT, name)
        if os.path.isfile(path) and name.lower().endswith(".svg"):
            artifacts.append(
                {
                    "name": name,
                    "url": f"/outputs/{name}",
                    "mtime": os.path.getmtime(path),
                    "size": os.path.getsize(path),
                }
            )
    return artifacts


def split_queries(query_text):
    return [line.strip() for line in query_text.splitlines() if line.strip()]


def run_source(source, query_text="", include_tokens=True, include_ast=True, backend="interpreter"):
    stdout = io.StringIO()
    try:
        tokens, ast = parse_program(source)
        # Semantic analysis -- surfaces undefined vars, bad arity, etc.
        analyze(ast)
        # Optimization passes -- constant folding + dead code elimination.
        ast, opt_stats = optimize(ast)
        ir_text = disassemble(compile_program(ast)) if include_ast else ""
        engine = VectorCillyVM() if backend == "vm" else VectorCillyInterpreter()
        query_results = []
        with contextlib.redirect_stdout(stdout):
            if backend == "vm":
                result = engine.execute(ast)
            else:
                result = engine.eval(ast)
            for query in split_queries(query_text):
                _, query_ast = parse_program(query)
                if backend == "vm":
                    value = engine.execute(query_ast)
                else:
                    value = engine.eval(query_ast)
                query_results.append(
                    {
                        "expression": query,
                        "value": None if value is None else format_value(value),
                    }
                )
        return {
            "ok": True,
            "stdout": stdout.getvalue(),
            "result": None if result is None else format_value(result),
            "queries": query_results,
            "tokens": [repr(token) for token in tokens] if include_tokens else [],
            "ast": dump_ast(ast) if include_ast else "",
            "ir": ir_text,
            "optimizer": opt_stats.as_dict(),
            "backend": backend,
            "artifacts": output_artifacts(),
        }
    except SemanticError as exc:
        return {
            "ok": False,
            "stdout": stdout.getvalue(),
            "error": str(exc),
            "traceback": "",
            "queries": [],
            "tokens": [],
            "ast": "",
            "ir": "",
            "artifacts": output_artifacts(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "stdout": stdout.getvalue(),
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "queries": [],
            "tokens": [],
            "ast": "",
            "ir": "",
            "artifacts": output_artifacts(),
        }


def example_files():
    result = []
    if not os.path.isdir(EXAMPLES_ROOT):
        return result
    for root, dirs, files in os.walk(EXAMPLES_ROOT):
        dirs.sort()
        for fname in sorted(files):
            if not fname.endswith(".vcilly"):
                continue
            path = os.path.join(root, fname)
            rel = os.path.relpath(path, EXAMPLES_ROOT)
            # 用 "/" 作为分隔符，子文件夹示例名带上目录前缀
            name = rel.replace(os.sep, "/")
            with open(path, "r", encoding="utf-8") as f:
                result.append({"name": name, "content": f.read()})
    return result


class VectorCillyHandler(BaseHTTPRequestHandler):
    server_version = "VectorCillyWeb/1.0"

    def log_message(self, fmt, *args):
        print("[web]", fmt % args)

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw or "{}")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/examples":
            return self.send_json({"examples": example_files()})
        if path == "/api/artifacts":
            return self.send_json({"artifacts": output_artifacts()})
        if path.startswith("/outputs/"):
            return self.serve_file(OUTPUT_ROOT, path[len("/outputs/") :])
        if path == "/":
            path = "/index.html"
        return self.serve_file(WEB_ROOT, path.lstrip("/"))

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            data = self.read_json()
            if path == "/api/run":
                source = data.get("source", "")
                queries = data.get("queries", "")
                backend = data.get("backend", "interpreter")
                return self.send_json(run_source(source, queries, backend=backend))
            if path == "/api/batch":
                files = data.get("files", [])
                results = []
                for item in files:
                    name = item.get("name", "untitled.vcilly")
                    content = item.get("content", "")
                    result = run_source(content, include_tokens=False, include_ast=False)
                    result["name"] = name
                    results.append(result)
                return self.send_json({"results": results, "artifacts": output_artifacts()})
            return self.send_json({"ok": False, "error": "not found"}, 404)
        except Exception as exc:
            return self.send_json(
                {"ok": False, "error": str(exc), "traceback": traceback.format_exc()},
                500,
            )

    def serve_file(self, root, rel_path):
        rel_path = rel_path.replace("\\", "/").lstrip("/")
        target = os.path.abspath(os.path.join(root, rel_path))
        root_abs = os.path.abspath(root)
        if not (target == root_abs or target.startswith(root_abs + os.sep)):
            return self.send_error(403)
        if not os.path.isfile(target):
            return self.send_error(404)
        ctype = mimetypes.guess_type(target)[0] or "application/octet-stream"
        with open(target, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ensure_dirs()
    port = int(os.environ.get("VECTOR_CILLY_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), VectorCillyHandler)
    print(f"Vector Cilly web app: http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
