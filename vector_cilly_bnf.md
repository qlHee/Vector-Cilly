# Vector Cilly 核心文法

```ebnf
program      : separator* statement* EOF ;
separator    : NEWLINE | ';' ;

statement    : block
             | if_statement
             | while_statement
             | for_statement
             | function_def
             | 'return' expression?
             | 'break'
             | 'continue'
             | ('let' | 'var') ID '=' expression
             | ID '=' expression
             | postfix '=' expression          (* indexed assignment: A[i] = e *)
             | expression ;

block        : '{' separator* statement* '}' ;
if_statement : 'if' '(' expression ')' statement ('else' statement)? ;
while_statement : 'while' '(' expression ')' statement ;
for_statement   : 'for' '(' ID 'in' expression ')' statement ;
function_def    : ('func' | 'fn' | 'def') ID '(' param_list? ')' block ;
param_list      : ID (',' ID)* ;

expression   : range ;
range        : logical_or (':' logical_or (':' logical_or)?)? ;
logical_or   : logical_and ('||' | 'or') logical_and)* ;
logical_and  : comparison (('&&' | 'and') comparison)* ;
comparison   : additive (('=='|'!='|'<'|'<='|'>'|'>=') additive)* ;
additive     : multiplicative (('+'|'-') multiplicative)* ;
multiplicative
             : power (('*'|'/'|'.*'|'./') power)* ;
power        : unary (('**'|'.^') power)? ;
unary        : ('+'|'-'|'!'|'not') unary | postfix ;
postfix      : primary ("'" | '[' index_list? ']' | '(' argument_list? ')')* ;
primary      : NUMBER
             | STRING
             | 'true'
             | 'false'
             | lambda
             | ID
             | '(' expression ')'
             | matrix_literal ;

lambda       : ('func' | 'fn' | 'def') '(' param_list? ')' block ;
matrix_literal
             : '[' matrix_row (';' matrix_row)* ']' ;
matrix_row   : expression (',' expression)* ;
argument_list: expression (',' expression)* ;
index_list   : index_item (',' index_item)* ;
index_item   : ':'
             | comparison
             | comparison ':' comparison? ;
```

说明：

- `[1,2,3]` 表示向量，`[1,2;3,4]` 表示矩阵，嵌套矩阵字面量表示张量。
- `1:5` 生成闭区间向量 `[1,2,3,4,5]`，`1:2:9` 生成 `[1,3,5,7,9]`。
- `A'` 是转置，`A[0,1]` 是二维索引，`A[:,1]` 是列切片，`A[0,1] = x` 是按下标赋值。
- `.* ./ .^` 是 NumPy/MATLAB 风格逐元素运算。
- 函数调用现在是后缀运算（`postfix`），因此 `f(x)(y)`、`make_adder(3)(4)` 这类高阶调用都成立。
- `func`/`fn`/`def` 关键字等价，既能定义具名函数，也能作为匿名 lambda 表达式；函数是一等值，支持递归与闭包。
- 逻辑运算 `and`/`or`（或 `&&`/`||`）支持短路求值，`not`（或 `!`）取逻辑非。
- `for (x in v) { ... }` 遍历向量元素或矩阵的行；`break`/`continue` 控制循环。
- 稀疏矩阵通过内置函数而非新语法接入：`sparse(A)` / `dense(S)` / `nnz(X)` 都是普通函数调用（`postfix` 的 `(...)` 形式），
  `SparseMatrix` 是一等运行时值，参与 `+ - *`、`dot`、`sum`、`shape` 等已有运算，因此核心文法无需扩展。

## 编译流水线

```
源代码
  └─ 词法分析  (lexer.py)        → Token 流
  └─ 语法分析  (parser.py)       → AST（节点带 line:column）
  └─ 语义分析  (semantic.py)     → 未定义变量 / 重复声明 / break-return 位置
  │                                / 实参个数 / 字面量矩阵乘维度检查
  └─ 优化      (optimizer.py)    → 常量折叠 + 死代码消除
  └─ 后端：
       ├─ 树遍历解释器 (interpreter.py)
       └─ 中间代码生成 (ir.py) → 栈式字节码 → 虚拟机 (vm.py)
```

两个后端共用 `runtime.py`，对公共语言子集语义完全一致（测试中逐项交叉校验）。
```
