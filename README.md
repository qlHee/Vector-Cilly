# Vector Cilly 运行说明

Vector Cilly 是一个小型线性代数语言：手写词法分析器、递归下降语法分析器、AST、语义分析、编译优化、中间代码生成（字节码）+ 栈式虚拟机，以及环境式树遍历解释器和运行时内置函数。完整编译流水线见 `vector_cilly_bnf.md`。

本项目可通过命令行、桌面应用、网页三种方式使用，效果相同，网页和桌面应用体验更佳。


## 网页版启动：

```bash
python web_app/server.py
```

## 应用版启动：

```bash
python desktop_app/app.py
```

## 命令行运行

```bash
python run_vector_cilly.py examples/full_demo.vcilly
python run_vector_cilly.py examples/full_demo.vcilly --tokens --ast --ir --stats
python run_vector_cilly.py examples/full_demo.vcilly --vm   # 用字节码虚拟机执行
python run_vector_cilly.py examples/extended_features.vcilly --ir --stats --vm  # 函数/递归/for/闭包/矩阵求导/下标赋值
python run_vector_cilly.py examples/sparse_matrix.vcilly        # 稀疏矩阵演示
python run_vector_cilly.py examples/sparse_matrix.vcilly --vm   # 两后端结果一致
python run_vector_cilly.py            # 不带文件名进入 REPL
python test_vector_cilly.py
```

CLI 开关：`--tokens` Token 流，`--ast` 语法树，`--ir` 字节码反汇编，`--vm` 虚拟机后端，`--stats` 优化统计，`--no-check`/`--no-opt` 跳过语义分析/优化，`--repl` 交互模式。

## 目录结构

```text
final_task/
  vector_cilly/          核心实现：token / lexer / parser / ast
                         + semantic（语义分析）/ optimizer（优化）
                         + ir（字节码生成）/ vm（虚拟机）/ interpreter / runtime
  examples/              单文件演示程序
  batch_samples/         网页版和应用版的批量运行样例
  output/                plot/imshow 生成的 SVG 输出
  web_app/               网页版：server.py + static 前端资源
  desktop_app/           应用版：app.py + README.md
  run_vector_cilly.py    命令行运行入口（含 REPL）
  test_vector_cilly.py   自动测试
```

## 已实现功能

- 标量、向量、矩阵、任意维张量。
- `+ - * / **`，其中 `*` 支持标量乘、点积、矩阵乘、矩阵向量乘。
- 点积 `dot(a,b)`、转置 `A'`/`transpose(A)`、逆矩阵 `inverse(A)`、行列式 `det(A)`。
- 自动求导：`variable(x)`、`grad(y, x)`，支持 `+ - * / ** sin cos exp log` 的反向传播；
  **`variable` 支持向量/矩阵**，`grad(loss, w)` 返回同形状梯度张量。
- 张量运算：嵌套张量字面量、`shape`、`reshape`、`permute`、`sum`。
- 绘图支持：`plot(v, "x.svg")`、`plot(x, y, "x.svg")`、`imshow(A, "x.svg")` 输出 SVG。
- 类 MATLAB / NumPy 语法：`[1,2;3,4]`、`1:5`、`1:2:9`、`A[0,1]`、`A[:,1]`、`.* ./ .^`、`zeros/ones/eye/linspace/reshape`。
- **控制流与函数**：`if/else`、`while`、`for (x in v)`、`break`/`continue`/`return`、
  用户自定义函数 `func f(a,b){...}`（支持递归、闭包、lambda、高阶函数）。
- **逻辑运算**：`and`/`or`/`not`（或 `&& || !`），短路求值；按下标赋值 `A[i,j] = x`；`len()` 取长度。
- **稀疏矩阵**：`sparse(A)` 把稠密矩阵/向量转为 COO 稀疏表示，`dense(S)` 还原，`nnz(X)` 取非零元个数；
  `+ - *`、`dot`、`sum`、`shape` 已稀疏化（稀疏±稀疏、标量×稀疏、稀疏矩阵乘、稀疏点积保持稀疏，混合运算自动稠密化），两个后端结果一致。
- **编译原理流水线**：独立语义分析（未定义变量/重复声明/break-return 位置/实参个数/字面量矩阵乘维度检查）、
  常量折叠 + 死代码消除优化、字节码生成 + 栈式虚拟机（`--vm`），两个后端语义一致。

## 测试样例
见examples文件夹，说明见examples.md
