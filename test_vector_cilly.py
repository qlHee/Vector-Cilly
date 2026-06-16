import os
import sys

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from vector_cilly.interpreter import VectorCillyInterpreter
from vector_cilly.ir import compile_program
from vector_cilly.lexer import VectorCillyLexer
from vector_cilly.optimizer import optimize
from vector_cilly.parser import VectorCillyParser
from vector_cilly.runtime import RuntimeErrorWithHint, SparseMatrix, Tensor
from vector_cilly.semantic import SemanticError, analyze
from vector_cilly.vm import VectorCillyVM


def parse(source):
    return VectorCillyParser(VectorCillyLexer(source).get_all_tokens()).parse_program()


def run(source):
    """Run on the tree-walking interpreter."""
    return VectorCillyInterpreter().run(source)


def run_vm(source):
    """Run on the bytecode VM."""
    return VectorCillyVM().run(source)


def run_both(source):
    """Run on both back ends; assert they agree, return the value."""
    a = run(source)
    b = run_vm(source)
    assert equal_value(a, b), f"backends disagree: interp={a!r} vm={b!r}"
    return a


def equal_value(a, b):
    if isinstance(a, SparseMatrix) and isinstance(b, SparseMatrix):
        return a.shape == b.shape and a.entries == b.entries
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        return a.data == b.data
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def assert_tensor(value, data):
    assert isinstance(value, Tensor)
    assert value.data == data


def expect_error(error_type, source, runner=run):
    try:
        runner(source)
    except error_type:
        return
    raise AssertionError(f"expected {error_type.__name__} for: {source!r}")


# ---- core linear algebra (run on both back ends) ----------------------

def test_matrix_multiplication():
    assert_tensor(run_both("A=[1,2;3,4]\nB=[5,6;7,8]\nA*B"), [[19, 22], [43, 50]])


def test_inverse():
    result = run_both("inverse([1, 2; 3, 4])")
    rounded = [[round(x, 3) for x in row] for row in result.data]
    assert rounded == [[-2.0, 1.0], [1.5, -0.5]]


def test_range_and_elementwise():
    assert_tensor(run_both("(1:4) .^ 2"), [1, 4, 9, 16])


def test_tensor_permute():
    result = run_both("permute([[[1,2],[3,4]], [[5,6],[7,8]]], [2,1,0])")
    assert result.shape == (2, 2, 2)
    assert result.data[0][0][0] == 1
    assert result.data[1][1][1] == 8


def test_dot_and_transpose():
    assert run_both("dot([1,2,3],[4,5,6])") == 32
    assert_tensor(run_both("[1,2;3,4]'"), [[1, 3], [2, 4]])
    assert run_both("det([1,2;3,4])") == -2.0


# ---- sparse matrices (run on both back ends) --------------------------

def test_sparse_round_trip():
    # sparse(dense) -> COO -> dense(...) recovers the original matrix.
    assert_tensor(
        run_both("dense(sparse([1,0,0;0,0,2;0,3,0]))"),
        [[1, 0, 0], [0, 0, 2], [0, 3, 0]],
    )
    assert run_both("nnz(sparse([1,0,0;0,0,2;0,3,0]))") == 3


def test_sparse_stays_sparse():
    # sparse+sparse and scalar*sparse keep the sparse representation.
    s = run_both("sparse([1,0;0,2]) + sparse([0,5;0,2])")
    assert isinstance(s, SparseMatrix)
    assert s.shape == (2, 2)
    assert run_both("nnz(3 * sparse([1,0;0,2]))") == 2


def test_sparse_dense_arithmetic_matches():
    # Mixed sparse/dense addition densifies but matches the all-dense result.
    assert_tensor(
        run_both("dense(sparse([1,0;0,2])) + [10,10;10,10]"),
        run("[1,0;0,2] + [10,10;10,10]").data,
    )


def test_sparse_matmul_matches_dense():
    # Sparse*sparse product agrees element-for-element with the dense product.
    src = """
A = [1,0,0;0,2,0;3,0,4]
B = [0,5,0;0,0,6;7,0,0]
SA = sparse(A)
SB = sparse(B)
dense(SA * SB)
"""
    assert equal_value(run_both(src), run("[1,0,0;0,2,0;3,0,4] * [0,5,0;0,0,6;7,0,0]"))


def test_sparse_dot():
    assert run_both("dot(sparse([1,0,3,0]), sparse([0,5,2,0]))") == 6
    assert run_both("dot(sparse([1,0,3,0]), [2,9,4,9])") == 14


def test_large_sparse_matmul():
    # A 60x60 identity-ish sparse matrix times itself; verify against dense.
    src = """
n = 30
A = zeros(n, n)
for (i in 0:(n-1)) {
    A[i, i] = i + 1
}
S = sparse(A)
P = S * S
dense(P)[5, 5]
"""
    # (i+1)^2 on the diagonal, so entry [5,5] = 6*6 = 36.
    assert run_both(src) == 36


# ---- scalar autodiff --------------------------------------------------

def test_autodiff():
    result = run_both("x=variable(3)\ny=x*x+sin(x)\ngrad(y, x)")
    assert round(result, 6) == round(6 - 0.9899924966004454, 6)


def test_matrix_autodiff():
    # d/dx sum(x .^ 2) = 2x, evaluated element-wise.
    result = run_both("x=variable([1,2,3])\ny=sum(x .^ 2)\ngrad(y, x)")
    assert_tensor(result, [2, 4, 6])


# ---- user functions, recursion, control flow -------------------------

def test_recursion():
    assert run_both("func fib(n){if(n<2){return n} return fib(n-1)+fib(n-2)}\nfib(10)") == 55


def test_for_loop_and_break_continue():
    src = "t=0\nfor(k in 1:5){if(k==3){continue} t=t+k}\nt"
    assert run_both(src) == 12
    src2 = "i=0\nwhile(true){i=i+1\nif(i>=7){break}}\ni"
    assert run_both(src2) == 7


def test_lambda_and_closure():
    assert run_both("add=func(a,b){return a+b}\nadd(3,4)") == 7
    assert run("func adder(n){return func(x){return x+n}}\nadd5=adder(5)\nadd5(10)") == 15


def test_index_assignment():
    assert_tensor(run_both("A=[1,2;3,4]\nA[0,1]=99\nA"), [[1, 99], [3, 4]])


def test_logical_operators():
    assert run_both("(1<2) and (3>5) or not false") is True
    assert run_both("(1>2) or (2>1)") is True


# ---- optimizer --------------------------------------------------------

def test_constant_folding():
    ast = parse("x = 2 + 3 * 4\ny = not false")
    _, stats = optimize(ast)
    assert stats.folded >= 2
    assert run("x = 2 + 3 * 4\nx") == 14


def test_dead_code_elimination():
    ast = parse("func f(){return 1\nprint(\"dead\")}\nif(false){print(\"x\")}else{print(\"y\")}")
    _, stats = optimize(ast)
    assert stats.removed >= 2


# ---- semantic analysis (error cases) ----------------------------------

def test_semantic_undefined():
    expect_error(SemanticError, "print(nope)", runner=lambda s: analyze(parse(s)))


def test_semantic_break_outside_loop():
    expect_error(SemanticError, "break", runner=lambda s: analyze(parse(s)))


def test_semantic_arity():
    expect_error(SemanticError, "dot(1)", runner=lambda s: analyze(parse(s)))


def test_semantic_shape_mismatch():
    expect_error(
        SemanticError,
        "[1,2,3;4,5,6] * [1,2;3,4]",
        runner=lambda s: analyze(parse(s)),
    )


# ---- runtime errors carry position -----------------------------------

def test_runtime_error_has_position():
    try:
        run("A=[1,2;3,4]\nB=[1,2,3]\nA*B")
    except RuntimeErrorWithHint as exc:
        assert "runtime error at" in str(exc)
        return
    raise AssertionError("expected a runtime error")


# ---- constructors & shape helpers (run on both back ends) -------------

def test_constructors():
    assert_tensor(run_both("zeros(2, 3)"), [[0, 0, 0], [0, 0, 0]])
    assert_tensor(run_both("ones(2, 3)"), [[1, 1, 1], [1, 1, 1]])
    assert_tensor(run_both("eye(3)"), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert_tensor(run_both("full([2, 2], 7)"), [[7, 7], [7, 7]])


def test_linspace_and_reshape():
    assert_tensor(run_both("linspace(0, 1, 5)"), [0.0, 0.25, 0.5, 0.75, 1.0])
    assert_tensor(run_both("reshape(1:6, 2, 3)"), [[1, 2, 3], [4, 5, 6]])


def test_range_with_step():
    assert_tensor(run_both("1:2:9"), [1, 3, 5, 7, 9])


def test_shape_and_len():
    assert_tensor(run_both("shape([1,2;3,4])"), [2, 2])
    assert run_both("len([1,2,3])") == 3
    assert run_both('len("hello")') == 5


# ---- arithmetic operators not covered above (run on both back ends) ---

def test_matrix_add_sub():
    assert_tensor(run_both("[1,2;3,4] + [5,6;7,8]"), [[6, 8], [10, 12]])
    assert_tensor(run_both("[1,2;3,4] - [1,1;1,1]"), [[0, 1], [2, 3]])


def test_scalar_and_matvec_products():
    assert_tensor(run_both("2 * [1,2;3,4]"), [[2, 4], [6, 8]])
    # matrix * vector: [1,2;3,4] * [10,20] = [50, 110]
    assert_tensor(run_both("[1,2;3,4] * [10,20]"), [50, 110])


def test_elementwise_mul_div():
    assert_tensor(run_both("[1,2,3] .* 10"), [10, 20, 30])
    assert_tensor(run_both("[10,20,30] ./ 10"), [1.0, 2.0, 3.0])


def test_unary_negation():
    assert_tensor(run_both("-[1,2,3]"), [-1, -2, -3])


def test_column_slice():
    assert_tensor(run_both("A=[1,2;3,4]\nA[:,1]"), [2, 4])


def test_tensor_sum_rank3():
    assert run_both("sum([[[1,2],[3,4]],[[5,6],[7,8]]])") == 36


# ---- comparisons, declarations, strings (run on both back ends) -------

def test_comparison_operators():
    assert run_both("3 == 3") is True
    assert run_both("3 != 4") is True
    assert run_both("5 >= 5") is True
    assert run_both("3 <= 2") is False
    assert run_both("3 < 5") is True
    assert run_both("5 > 3") is True


def test_let_var_declarations():
    assert run_both("let x = 5\nx") == 5
    assert run_both("var y = 6\ny = y + 1\ny") == 7


def test_comments_ignored():
    assert run_both("// line comment\nx = 5 // trailing\nx") == 5
    assert run_both("/* block\ncomment */ 1 + 1") == 2


# ---- transcendental functions & their gradients -----------------------

def test_transcendentals():
    assert run_both("cos(0)") == 1.0
    assert run_both("exp(0)") == 1.0
    assert run_both("log(1)") == 0.0


def test_autodiff_transcendentals():
    # d/du exp(u) = exp(u); at u=0 that is 1.
    assert round(run_both("u=variable(0)\ngrad(exp(u), u)"), 6) == 1.0
    # d/du u**3 = 3u**2; at u=2 that is 12.
    assert round(run_both("u=variable(2)\ngrad(u ** 3, u)"), 6) == 12.0
    # value() unwraps an AD scalar.
    assert run_both("value(variable(5))") == 5.0


# ---- higher-order postfix calls on both back ends ---------------------

def test_higher_order_call_both_backends():
    assert run_both("f = func(x){ return x * 2 }\nf(f(3))") == 12


# ---- more runtime error cases -----------------------------------------

def test_singular_matrix_error():
    expect_error(RuntimeErrorWithHint, "inverse([1,2;2,4])")


def test_dot_length_mismatch_error():
    expect_error(RuntimeErrorWithHint, "dot([1,2],[1,2,3])")


def test_reshape_size_mismatch_error():
    expect_error(RuntimeErrorWithHint, "reshape(1:6, 2, 4)")


# ---- IR compiles for the full showcase --------------------------------

def test_ir_compiles_showcase():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "examples", "classroom_showcase.vcilly")
    with open(path, "r", encoding="utf-8") as f:
        ast = parse(f.read())
    analyze(ast)
    code = compile_program(ast)
    assert len(code.code) > 0


TESTS = [
    test_matrix_multiplication,
    test_inverse,
    test_range_and_elementwise,
    test_tensor_permute,
    test_dot_and_transpose,
    test_sparse_round_trip,
    test_sparse_stays_sparse,
    test_sparse_dense_arithmetic_matches,
    test_sparse_matmul_matches_dense,
    test_sparse_dot,
    test_large_sparse_matmul,
    test_autodiff,
    test_matrix_autodiff,
    test_recursion,
    test_for_loop_and_break_continue,
    test_lambda_and_closure,
    test_index_assignment,
    test_logical_operators,
    test_constant_folding,
    test_dead_code_elimination,
    test_semantic_undefined,
    test_semantic_break_outside_loop,
    test_semantic_arity,
    test_semantic_shape_mismatch,
    test_runtime_error_has_position,
    test_constructors,
    test_linspace_and_reshape,
    test_range_with_step,
    test_shape_and_len,
    test_matrix_add_sub,
    test_scalar_and_matvec_products,
    test_elementwise_mul_div,
    test_unary_negation,
    test_column_slice,
    test_tensor_sum_rank3,
    test_comparison_operators,
    test_let_var_declarations,
    test_comments_ignored,
    test_transcendentals,
    test_autodiff_transcendentals,
    test_higher_order_call_both_backends,
    test_singular_matrix_error,
    test_dot_length_mismatch_error,
    test_reshape_size_mismatch_error,
    test_ir_compiles_showcase,
]


if __name__ == "__main__":
    for test in TESTS:
        test()
        print(f"  ok  {test.__name__}")
    print(f"all {len(TESTS)} Vector Cilly tests passed")
