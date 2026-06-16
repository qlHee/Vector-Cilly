import argparse
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from web_app.server import EXAMPLES_ROOT, OUTPUT_ROOT, example_files, output_artifacts, run_source


SNIPPETS = {
    "矩阵": {
        "code": "A = [1, 2; 3, 4]\nB = [5, 6; 7, 8]\n",
        "query": "A * B\ninverse(A)\ndet(A)\n",
    },
    "求导": {
        "code": "x = variable(3)\ny = x * x + sin(x)\n",
        "query": "value(y)\ngrad(y, x)\n",
    },
    "张量": {
        "code": "T = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]\n",
        "query": "shape(T)\nsum(T)\npermute(T, [2, 1, 0])\n",
    },
    "绘图": {
        "code": (
            'x = 1:8\n'
            'y = x .^ 2\n'
            'plot(x, y, "final_task/output/app_plot.svg")\n'
            'imshow([1, 2; 3, 4], "final_task/output/app_heatmap.svg")\n'
        ),
        "query": "y\n",
    },
}


def default_queries_for(name):
    if name == "manual_query_demo.vcilly":
        return "value(y)\ngrad(y, x)\nA * B\ninverse(A)"
    if name == "autodiff.vcilly":
        return "value(y)\ngrad(y, x)"
    if name == "numpy_style.vcilly":
        return "A * B\n(A * B)'\nones(2, 3) .* 7"
    return ""


class VectorCillyDesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vector Cilly Desktop App")
        self.root.geometry("1280x760")
        self.examples = example_files()
        self.selected_artifact = None
        self.build_ui()
        self.load_default_example()

    def build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = ttk.Frame(self.root, padding=(12, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Vector Cilly Desktop App", font=("Microsoft YaHei UI", 16, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(header, text="代码区 · 求值区 · Token · AST · 批量运行 · SVG 产物").grid(
            row=1, column=0, sticky="w"
        )
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(header, textvariable=self.status_var, foreground="#0f766e").grid(row=0, column=1, rowspan=2)

        body = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        body.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        left = ttk.Frame(body, padding=8)
        right = ttk.Frame(body, padding=8)
        body.add(left, weight=1)
        body.add(right, weight=1)

        self.build_left(left)
        self.build_right(right)

    def build_left(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        controls = ttk.Frame(parent)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="示例").grid(row=0, column=0, padx=(0, 6))
        self.example_var = tk.StringVar()
        self.example_combo = ttk.Combobox(
            controls,
            textvariable=self.example_var,
            values=[item["name"] for item in self.examples],
            state="readonly",
        )
        self.example_combo.grid(row=0, column=1, sticky="ew", padx=(0, 6))
        self.example_combo.bind("<<ComboboxSelected>>", lambda _event: self.load_selected_example())
        ttk.Button(controls, text="运行", command=self.run_code).grid(row=0, column=2, padx=(0, 6))
        ttk.Button(controls, text="清空求值区", command=self.clear_queries).grid(row=0, column=3)

        ttk.Label(parent, text="代码区：写变量定义和计算过程").grid(row=1, column=0, sticky="w")
        self.code_text = tk.Text(parent, height=20, undo=True, wrap="none", font=("Consolas", 11))
        self.code_text.grid(row=2, column=0, sticky="nsew", pady=(4, 8))

        ttk.Label(parent, text="求值表达式：每行一个，例如 value(y)、grad(y, x)").grid(row=3, column=0, sticky="w")
        self.query_text = tk.Text(parent, height=6, undo=True, wrap="none", font=("Consolas", 11))
        self.query_text.grid(row=4, column=0, sticky="ew", pady=(4, 8))

        snippets = ttk.Frame(parent)
        snippets.grid(row=5, column=0, sticky="ew", pady=(0, 8))
        for i, name in enumerate(SNIPPETS):
            ttk.Button(snippets, text=name, command=lambda n=name: self.insert_snippet(n)).grid(
                row=0, column=i, padx=(0, 6)
            )

        batch = ttk.Frame(parent)
        batch.grid(row=6, column=0, sticky="ew")
        ttk.Button(batch, text="选择文件批量运行", command=self.run_batch_files).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(batch, text="打开输出目录", command=lambda: self.open_path(OUTPUT_ROOT)).grid(row=0, column=1)

    def build_right(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(parent)
        self.tabs.grid(row=0, column=0, sticky="nsew")

        self.output_text = self.add_text_tab("输出")
        self.tokens_text = self.add_text_tab("Token")
        self.ast_text = self.add_text_tab("AST")
        self.batch_text = self.add_text_tab("批量")

        image_tab = ttk.Frame(self.tabs, padding=8)
        image_tab.columnconfigure(0, weight=1)
        image_tab.rowconfigure(0, weight=1)
        self.artifact_list = tk.Listbox(image_tab, font=("Consolas", 11))
        self.artifact_list.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        self.artifact_list.bind("<<ListboxSelect>>", self.on_artifact_select)
        buttons = ttk.Frame(image_tab)
        buttons.grid(row=1, column=0, sticky="ew")
        ttk.Button(buttons, text="刷新图像列表", command=self.refresh_artifacts).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(buttons, text="打开选中 SVG", command=self.open_selected_artifact).grid(row=0, column=1)
        self.tabs.add(image_tab, text="图像")

    def add_text_tab(self, title):
        frame = ttk.Frame(self.tabs, padding=8)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        text = tk.Text(frame, wrap="word", font=("Consolas", 11))
        text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        text.configure(yscrollcommand=scrollbar.set)
        self.tabs.add(frame, text=title)
        return text

    def set_text(self, widget, content):
        widget.delete("1.0", tk.END)
        widget.insert("1.0", content)

    def get_text(self, widget):
        return widget.get("1.0", tk.END).strip()

    def load_default_example(self):
        if not self.examples:
            return
        preferred = next((item for item in self.examples if item["name"] == "manual_query_demo.vcilly"), self.examples[0])
        self.example_var.set(preferred["name"])
        self.load_example(preferred)

    def load_selected_example(self):
        name = self.example_var.get()
        item = next((example for example in self.examples if example["name"] == name), None)
        if item:
            self.load_example(item)

    def load_example(self, item):
        self.set_text(self.code_text, item["content"])
        self.set_text(self.query_text, default_queries_for(item["name"]))
        self.status_var.set(f"Loaded {item['name']}")

    def insert_snippet(self, name):
        snippet = SNIPPETS[name]
        self.code_text.insert(tk.INSERT, snippet["code"])
        if self.get_text(self.query_text):
            self.query_text.insert(tk.END, "\n")
        self.query_text.insert(tk.END, snippet["query"])
        self.status_var.set(f"Inserted {name}")

    def clear_queries(self):
        self.set_text(self.query_text, "")
        self.status_var.set("Query area cleared")

    def run_code(self):
        self.status_var.set("Running")
        result = run_source(self.get_text(self.code_text), self.get_text(self.query_text))
        self.render_result(result)

    def render_result(self, result):
        if result["ok"]:
            query_lines = []
            for item in result["queries"]:
                query_lines.append(f"{item['expression']} = {item['value']}")
            stdout = result["stdout"].strip() or "(程序没有 print 输出)"
            output = [
                "状态: 成功",
                f"求值项数: {len(result['queries'])}",
                f"Print 行数: {len([line for line in result['stdout'].splitlines() if line.strip()])}",
                "",
                "求值结果:",
                "\n".join(query_lines) if query_lines else "(没有填写求值表达式)",
                "",
                "Print 输出:",
                stdout,
            ]
            self.set_text(self.output_text, "\n".join(output))
            self.set_text(self.tokens_text, "\n".join(result["tokens"]))
            self.set_text(self.ast_text, result["ast"])
            self.status_var.set("Done")
        else:
            self.set_text(
                self.output_text,
                "\n".join(
                    [
                        "状态: 失败",
                        "",
                        "错误:",
                        result.get("error", ""),
                        "",
                        "Traceback:",
                        result.get("traceback", ""),
                    ]
                ),
            )
            self.status_var.set("Error")
        self.refresh_artifacts()
        self.tabs.select(0)

    def run_batch_files(self):
        paths = filedialog.askopenfilenames(
            title="选择 Vector Cilly 文件",
            filetypes=[("Vector Cilly files", "*.vcilly *.txt"), ("All files", "*.*")],
            initialdir=EXAMPLES_ROOT,
        )
        if not paths:
            return
        lines = []
        for path in paths:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    source = f.read()
                result = run_source(source, include_tokens=False, include_ast=False)
                lines.append(f"===== {os.path.basename(path)} =====")
                if result["ok"]:
                    lines.append("OK")
                    if result["stdout"].strip():
                        lines.append(result["stdout"].strip())
                    if result["result"]:
                        lines.append(f"=> {result['result']}")
                else:
                    lines.append("ERROR")
                    lines.append(result.get("error", ""))
                lines.append("")
            except Exception as exc:
                lines.append(f"===== {os.path.basename(path)} =====")
                lines.append(f"ERROR: {exc}")
                lines.append("")
        self.set_text(self.batch_text, "\n".join(lines))
        self.refresh_artifacts()
        self.tabs.select(3)
        self.status_var.set("Batch done")

    def refresh_artifacts(self):
        self.artifact_list.delete(0, tk.END)
        for artifact in sorted(output_artifacts(), key=lambda item: item["mtime"], reverse=True):
            self.artifact_list.insert(tk.END, artifact["name"])

    def on_artifact_select(self, _event):
        selection = self.artifact_list.curselection()
        if selection:
            self.selected_artifact = self.artifact_list.get(selection[0])

    def open_selected_artifact(self):
        if not self.selected_artifact:
            messagebox.showinfo("提示", "请先选择一个 SVG 文件。")
            return
        self.open_path(os.path.join(OUTPUT_ROOT, self.selected_artifact))

    def open_path(self, path):
        if not os.path.exists(path):
            messagebox.showerror("错误", f"路径不存在: {path}")
            return
        os.startfile(os.path.abspath(path))


def self_test():
    result = run_source(
        "x = variable(2)\ny = exp(x) + x ** 3 - log(x)",
        "value(y)\ngrad(y, x)",
    )
    assert result["ok"], result
    assert len(result["queries"]) == 2, result
    print("desktop app self-test passed")


def main():
    parser = argparse.ArgumentParser(description="Vector Cilly desktop app")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    root = tk.Tk()
    VectorCillyDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
