# Vector Cilly 测试代码清单

这些文件用于网页或桌面应用，在下拉框中逐个选择运行。

## 作业要求中的必选和可选功能

目录：`examples/基础`

- `01_标量运算.vcilly`：标量表达式和运算优先级。
- `02_向量加减.vcilly`：向量定义、向量加法、向量减法。
- `03_矩阵加减.vcilly`：矩阵定义、矩阵加法、矩阵减法。
- `04_矩阵乘法.vcilly`：矩阵乘矩阵。
- `05_矩阵向量乘法.vcilly`：矩阵乘向量。
- `06_点积.vcilly`：`dot(a,b)` 和向量 `*` 点积。
- `07_转置.vcilly`：后缀转置 `A'` 和 `transpose(A)`。
- `08_逆矩阵与行列式.vcilly`：`inverse(A)`、`det(A)`。（可选扩展）
- `09_自动求导.vcilly`：标量自动求导 `variable/value/grad`。（扩展方向）
- `10_张量运算.vcilly`：三维张量、`shape`、`sum`、`permute`。（扩展方向）
- `11_绘图输出.vcilly`：`plot` 和 `imshow` 生成 SVG。（扩展方向）
- `12_类MATLAB语法.vcilly`：范围、切片、逐元素运算、`ones`。（扩展方向）
- `13_索引与切片.vcilly`：二维索引和行列切片。

## 额外功能

目录：`examples/扩展`

- `01_用户函数.vcilly`：自定义函数。
- `02_递归函数.vcilly`：递归。
- `03_匿名函数与高阶函数.vcilly`：匿名函数和函数作为参数。
- `04_闭包.vcilly`：闭包捕获变量。
- `05_for循环.vcilly`：`for (x in v)`。
- `06_break与continue.vcilly`：循环控制。
- `07_逻辑短路.vcilly`：`and/or/not`。
- `08_下标赋值.vcilly`：`A[i,j] = x`。
- `09_向量自动微分.vcilly`：向量/矩阵自动微分。
- `10_稀疏矩阵转换.vcilly`：`sparse/dense/nnz`。
- `11_稀疏矩阵运算.vcilly`：稀疏加法、标量乘、矩阵乘。
- `12_稀疏点积.vcilly`：稀疏向量点积。
- `13_常量折叠优化.vcilly`：网页优化统计中可看到常量折叠次数。
- `14_死代码消除.vcilly`：网页优化统计中可看到死代码删除次数。
- `15_IR字节码展示.vcilly`：在网页 `IR / 字节码` 标签页查看字节码。
- `16_VM后端执行.vcilly`：切换网页后端为 `字节码 VM` 后运行。
- `17_语义分析_未定义变量.vcilly`：故意触发未定义变量错误。
- `18_语义分析_参数个数错误.vcilly`：故意触发函数实参个数错误。
- `19_语义分析_矩阵维度错误.vcilly`：故意触发静态矩阵维度错误。
- `20_运行时错误定位.vcilly`：故意触发运行时错误，展示行列号定位。
- `21_len内置函数.vcilly`：`len()`。
- `22_矩阵行遍历.vcilly`：`for` 遍历矩阵行。

## 综合演示

目录：`examples`（根目录下的整段程序，单文件覆盖多个知识点，适合完整跑一遍而不是逐点演示）。

- `classroom_showcase.vcilly`：课堂综合演示，一个程序串起标量/向量/矩阵/张量取值、线性代数运算、转置/逆/行列式、MATLAB 与 NumPy 风格语法、张量运算、自动求导、`while`/`if` 控制流，以及 `plot`/`imshow` 绘图输出。
- `extended_features.vcilly`：扩展功能综合演示，覆盖自定义函数与递归（`factorial`/`fib`）、`for` 配合 `break`/`continue`、矩阵行遍历、逻辑短路、高阶函数与闭包（`make_adder`/`apply_twice`）、向量自动微分，以及下标赋值。
- `full_demo.vcilly`：方向三综合演示，展示矩阵乘法、转置、逆矩阵、点积，NumPy/MATLAB 风格的范围、索引、切片、逐元素运算，张量 `shape`/`permute`，标量自动求导，以及 `plot`/`imshow` 绘图。
- `sparse_matrix.vcilly`：稀疏矩阵综合演示，包含 `sparse`/`dense` 互转、`nnz`、稀疏加法、标量乘、稀疏矩阵乘法、稀疏向量点积，以及 30×30 对角稀疏矩阵的构造与相乘。
- `autodiff.vcilly`：标量自动求导的最小示例，对 `exp(x) + x ** 3 - log(x)` 取 `value` 和 `grad`。
- `numpy_style.vcilly`：NumPy 风格语法片段，`reshape`、矩阵乘法、后缀转置 `'`、`ones` 逐元素乘。
- `manual_query_demo.vcilly`：代码区/查询区配合演示，代码区定义 `variable` 与矩阵，查询区可询问 `value(y)`、`grad(y, x)`、`A * B`、`inverse(A)` 等。

