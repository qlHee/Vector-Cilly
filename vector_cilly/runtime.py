import math
import os


# Project directory = parent of the vector_cilly package. Used to resolve
# relative output paths so they work no matter what the project folder is
# renamed to and regardless of the current working directory.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_NAME = os.path.basename(PROJECT_DIR)


def resolve_output_path(path):
    """Resolve a user-supplied output path to an absolute location.

    Absolute paths are honored as-is. Relative paths are anchored at the
    project directory. If the path contains an "output" segment, everything
    before it is dropped, so any stray leading folder name (the project's
    current name, the legacy "final_task", a renamed "final_task2", etc.)
    is ignored and the file always lands in the project's own output dir.
    """
    if os.path.isabs(path):
        return path
    normalized = path.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if "output" in parts:
        parts = parts[parts.index("output"):]
    elif parts and parts[0] in (PROJECT_NAME, "final_task"):
        parts = parts[1:]
    return os.path.join(PROJECT_DIR, *parts) if parts else PROJECT_DIR


class RuntimeErrorWithHint(RuntimeError):
    pass


def is_scalar(value):
    return isinstance(value, (int, float, bool, ADScalar))


def raw_number(value):
    if isinstance(value, ADScalar):
        return value.value
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        return value
    raise RuntimeErrorWithHint(f"expect scalar number, got {type(value).__name__}")


def format_value(value):
    if isinstance(value, SparseMatrix):
        return value.to_display()
    if isinstance(value, Tensor):
        return value.to_display()
    if isinstance(value, ADScalar):
        return f"ad({value.value:g})"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    if callable(value):
        name = getattr(value, "name", None) or getattr(value, "__name__", "function")
        return f"<function {name}>"
    return str(value)


class Tensor:
    def __init__(self, data):
        self.data = data
        self.shape = infer_shape(data)

    def rank(self):
        return len(self.shape)

    def flat(self):
        result = []

        def walk(x):
            if isinstance(x, list):
                for item in x:
                    walk(item)
            else:
                result.append(x)

        walk(self.data)
        return result

    def to_display(self):
        if self.rank() == 1:
            return "[" + ", ".join(format_value(x) for x in self.data) + "]"
        if self.rank() == 2:
            rows = []
            for row in self.data:
                rows.append("[" + ", ".join(format_value(x) for x in row) + "]")
            return "[" + "; ".join(rows) + "]"
        return f"Tensor(shape={self.shape}, data={self.data})"


def _is_zero(value):
    """Treat plain numeric zeros (and zero-valued ADScalars) as structural zeros."""
    if isinstance(value, ADScalar):
        return value.value == 0
    if isinstance(value, bool):
        return value is False
    if isinstance(value, (int, float)):
        return value == 0
    return False


class SparseMatrix:
    """A sparse vector/matrix stored as a dictionary-of-keys COO format.

    `entries` maps an index tuple -> non-zero value. A rank-1 sparse value keys
    on `(i,)`; a rank-2 one keys on `(i, j)`. Only non-zero entries are stored,
    so memory scales with `nnz` rather than with the full shape. The same runtime
    operators that drive dense `Tensor`s are taught to recognise this type, so
    both the tree-walking interpreter and the bytecode VM gain sparse support
    without any new opcodes."""

    def __init__(self, shape, entries=None):
        self.shape = tuple(int(d) for d in shape)
        self.entries = {}
        if entries:
            for key, value in entries.items():
                if not _is_zero(value):
                    self.entries[tuple(int(k) for k in key)] = value

    def rank(self):
        return len(self.shape)

    def nnz(self):
        return len(self.entries)

    def get(self, key):
        return self.entries.get(tuple(int(k) for k in key), 0)

    def to_dense(self):
        """Materialise the sparse value back into a dense `Tensor`."""
        data = build_with_shape(self.shape, [0] * product(self.shape))
        for key, value in self.entries.items():
            target = data
            for axis in key[:-1]:
                target = target[axis]
            target[key[-1]] = value
        return Tensor(data)

    def scale(self, factor):
        """Multiply every stored entry by a scalar, preserving sparsity."""
        return SparseMatrix(self.shape, {k: v * factor for k, v in self.entries.items()})

    def to_display(self):
        kind = "vector" if self.rank() == 1 else "matrix"
        shape_text = "x".join(str(d) for d in self.shape)
        items = ", ".join(
            f"({', '.join(str(i) for i in key)})={format_value(value)}"
            for key, value in sorted(self.entries.items())
        )
        return f"sparse {kind} {shape_text} nnz={self.nnz()} {{{items}}}"

    def __eq__(self, other):
        if isinstance(other, SparseMatrix):
            return self.shape == other.shape and self.entries == other.entries
        return NotImplemented

    __hash__ = None


def to_sparse(value):
    """Build a SparseMatrix from a dense Tensor / nested list / existing sparse."""
    if isinstance(value, SparseMatrix):
        return value
    tensor = ensure_tensor(value)
    if tensor.rank() not in (1, 2):
        raise RuntimeErrorWithHint("sparse() expects a vector or matrix")
    entries = {}

    def collect(data, prefix):
        if isinstance(data, list):
            for i, item in enumerate(data):
                collect(item, prefix + (i,))
        else:
            if not _is_zero(data):
                entries[prefix] = data

    collect(tensor.data, ())
    return SparseMatrix(tensor.shape, entries)


def to_dense(value):
    """Inverse of sparse(): restore a SparseMatrix to a dense Tensor."""
    if isinstance(value, SparseMatrix):
        return value.to_dense()
    if isinstance(value, Tensor):
        return value
    return ensure_tensor(value)


def _densify(value):
    """Coerce a value to a dense Tensor when it is sparse, else leave it alone."""
    if isinstance(value, SparseMatrix):
        return value.to_dense()
    return value


def nnz(value):
    """Number of stored (structurally non-zero) entries."""
    if isinstance(value, SparseMatrix):
        return value.nnz()
    if isinstance(value, Tensor):
        return sum(0 if _is_zero(x) else 1 for x in value.flat())
    return 0 if _is_zero(value) else 1


def infer_shape(data):
    if not isinstance(data, list):
        return ()
    if len(data) == 0:
        return (0,)
    child_shape = infer_shape(data[0])
    for item in data[1:]:
        if infer_shape(item) != child_shape:
            raise RuntimeErrorWithHint("tensor literal must be rectangular")
    return (len(data),) + child_shape


def product(shape):
    result = 1
    for item in shape:
        result *= int(item)
    return result


def build_with_shape(shape, values):
    if len(shape) == 0:
        return values.pop(0)
    return [build_with_shape(shape[1:], values) for _ in range(int(shape[0]))]


def zeros(*dims):
    shape = tuple(int(raw_number(d)) for d in dims)
    return Tensor(build_with_shape(shape, [0] * product(shape)))


def ones(*dims):
    return Tensor(build_with_shape(tuple(int(raw_number(d)) for d in dims), [1] * product(dims)))


def full(shape_value, fill_value=0):
    shape = shape_from_value(shape_value)
    return Tensor(build_with_shape(shape, [fill_value] * product(shape)))


def shape_from_value(value):
    if isinstance(value, Tensor):
        if value.rank() == 1:
            return tuple(int(raw_number(x)) for x in value.data)
        raise RuntimeErrorWithHint("shape argument must be a vector")
    if isinstance(value, (list, tuple)):
        return tuple(int(raw_number(x)) for x in value)
    return (int(raw_number(value)),)


def eye(n):
    n = int(raw_number(n))
    return Tensor([[1 if i == j else 0 for j in range(n)] for i in range(n)])


def arange(start, end=None, step=1):
    if end is None:
        start, end = 1, start
    start = raw_number(start)
    end = raw_number(end)
    step = raw_number(step)
    if step == 0:
        raise RuntimeErrorWithHint("range step cannot be zero")
    values = []
    x = start
    if step > 0:
        while x <= end:
            values.append(x)
            x += step
    else:
        while x >= end:
            values.append(x)
            x += step
    return Tensor(values)


def linspace(start, end, count):
    start = raw_number(start)
    end = raw_number(end)
    count = int(raw_number(count))
    if count <= 1:
        return Tensor([start])
    step = (end - start) / (count - 1)
    return Tensor([start + i * step for i in range(count)])


def reshape(value, *dims):
    tensor = ensure_tensor(value)
    shape = tuple(int(raw_number(d)) for d in dims)
    flat = tensor.flat()
    if product(shape) != len(flat):
        raise RuntimeErrorWithHint(f"cannot reshape {tensor.shape} into {shape}")
    return Tensor(build_with_shape(shape, list(flat)))


def ensure_tensor(value):
    if isinstance(value, Tensor):
        return value
    if isinstance(value, list):
        return Tensor(value)
    raise RuntimeErrorWithHint("expect tensor")


def map_nested(fn, value):
    if isinstance(value, Tensor):
        return Tensor(map_nested(fn, value.data))
    if isinstance(value, list):
        return [map_nested(fn, item) for item in value]
    return fn(value)


def zip_nested(fn, left, right):
    if isinstance(left, Tensor):
        left = left.data
    if isinstance(right, Tensor):
        right = right.data
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise RuntimeErrorWithHint("shape mismatch")
        return [zip_nested(fn, a, b) for a, b in zip(left, right)]
    if isinstance(left, list):
        return [zip_nested(fn, a, right) for a in left]
    if isinstance(right, list):
        return [zip_nested(fn, left, b) for b in right]
    return fn(left, right)


def elementwise(fn, left, right):
    # Sparse operands fall back to a dense element-wise pass: a generic fn need
    # not satisfy fn(0,0)==0 (e.g. 0**0), so materialising is the safe choice.
    if isinstance(left, SparseMatrix) or isinstance(right, SparseMatrix):
        left = _densify(left)
        right = _densify(right)
    result = zip_nested(fn, left, right)
    return Tensor(result) if isinstance(result, list) else result


def _sparse_combine(fn, left, right):
    """Element-wise add/sub where fn(0, 0) == 0, so the result stays sparse when
    both operands are sparse. Mixed sparse/dense (or sparse/scalar) densifies."""
    if isinstance(left, SparseMatrix) and isinstance(right, SparseMatrix):
        if left.shape != right.shape:
            raise RuntimeErrorWithHint("shape mismatch")
        keys = set(left.entries) | set(right.entries)
        entries = {key: fn(left.get(key), right.get(key)) for key in keys}
        return SparseMatrix(left.shape, entries)
    return elementwise(fn, _densify(left), _densify(right))


def tensor_add(left, right):
    if isinstance(left, str) or isinstance(right, str):
        return str(left) + str(right)
    if isinstance(left, SparseMatrix) or isinstance(right, SparseMatrix):
        return _sparse_combine(lambda a, b: a + b, left, right)
    return elementwise(lambda a, b: a + b, left, right)


def tensor_sub(left, right):
    if isinstance(left, SparseMatrix) or isinstance(right, SparseMatrix):
        return _sparse_combine(lambda a, b: a - b, left, right)
    return elementwise(lambda a, b: a - b, left, right)


def tensor_div(left, right):
    return elementwise(lambda a, b: a / b, left, right)


def tensor_pow(left, right):
    return elementwise(lambda a, b: a**b, left, right)


def tensor_mul(left, right):
    if isinstance(left, SparseMatrix) or isinstance(right, SparseMatrix):
        return sparse_mul(left, right)
    if is_scalar(left) or is_scalar(right):
        return elementwise(lambda a, b: a * b, left, right)
    left = ensure_tensor(left)
    right = ensure_tensor(right)
    if left.rank() == 1 and right.rank() == 1:
        return dot(left, right)
    if left.rank() == 2 and right.rank() == 2:
        rows, inner = left.shape
        inner2, cols = right.shape
        if inner != inner2:
            raise RuntimeErrorWithHint("matrix multiplication shape mismatch")
        return Tensor(
            [
                [sum(left.data[i][k] * right.data[k][j] for k in range(inner)) for j in range(cols)]
                for i in range(rows)
            ]
        )
    if left.rank() == 2 and right.rank() == 1:
        rows, inner = left.shape
        if inner != right.shape[0]:
            raise RuntimeErrorWithHint("matrix-vector shape mismatch")
        return Tensor([sum(left.data[i][k] * right.data[k] for k in range(inner)) for i in range(rows)])
    if left.rank() == 1 and right.rank() == 2:
        inner = left.shape[0]
        inner2, cols = right.shape
        if inner != inner2:
            raise RuntimeErrorWithHint("vector-matrix shape mismatch")
        return Tensor([sum(left.data[k] * right.data[k][j] for k in range(inner)) for j in range(cols)])
    return elementwise(lambda a, b: a * b, left, right)


def sparse_mul(left, right):
    """Multiplication where at least one operand is a SparseMatrix.

    * scalar * sparse  -> sparse (only stored entries are scaled)
    * sparse(2D) * sparse(2D) -> sparse, computed directly over COO entries
    * mixed sparse/dense matmul / matrix-vector -> dense (the result is dense)
    """
    # Scalar on either side keeps the matrix sparse.
    if is_scalar(left):
        return _ensure_sparse_operand(right).scale(raw_number(left))
    if is_scalar(right):
        return _ensure_sparse_operand(left).scale(raw_number(right))

    left_was_sparse = isinstance(left, SparseMatrix)
    right_was_sparse = isinstance(right, SparseMatrix)

    # Sparse * sparse matrix product: iterate only the non-zero pairs.
    if (
        left_was_sparse
        and right_was_sparse
        and left.rank() == 2
        and right.rank() == 2
    ):
        rows, inner = left.shape
        inner2, cols = right.shape
        if inner != inner2:
            raise RuntimeErrorWithHint("matrix multiplication shape mismatch")
        # Group the right operand's entries by their row index for fast lookup.
        right_rows = {}
        for (k, j), value in right.entries.items():
            right_rows.setdefault(k, []).append((j, value))
        entries = {}
        for (i, k), a in left.entries.items():
            for j, b in right_rows.get(k, ()):  # only shared inner index k
                entries[(i, j)] = entries.get((i, j), 0) + a * b
        return SparseMatrix((rows, cols), entries)

    # Any other combination: fall back to the dense routine, then keep the
    # result sparse only if both inputs were sparse (dot of two sparse vectors
    # returns a scalar, handled inside dot()).
    result = tensor_mul(_densify(left), _densify(right))
    if left_was_sparse and right_was_sparse and isinstance(result, Tensor):
        return to_sparse(result)
    return result


def _ensure_sparse_operand(value):
    return value if isinstance(value, SparseMatrix) else to_sparse(value)


def dot(left, right):
    if isinstance(left, SparseMatrix) or isinstance(right, SparseMatrix):
        return sparse_dot(left, right)
    left = ensure_tensor(left)
    right = ensure_tensor(right)
    if left.rank() != 1 or right.rank() != 1 or left.shape != right.shape:
        raise RuntimeErrorWithHint("dot expects two vectors with same length")
    return sum(a * b for a, b in zip(left.data, right.data))


def sparse_dot(left, right):
    """Inner product of two vectors where at least one side is sparse: only the
    overlapping non-zero indices contribute."""
    left = _ensure_sparse_operand(left)
    right = _ensure_sparse_operand(right)
    if left.rank() != 1 or right.rank() != 1 or left.shape != right.shape:
        raise RuntimeErrorWithHint("dot expects two vectors with same length")
    shared = set(left.entries) & set(right.entries)
    return sum(left.entries[key] * right.entries[key] for key in shared)


def transpose(value):
    tensor = ensure_tensor(value)
    if tensor.rank() == 1:
        return Tensor([[x] for x in tensor.data])
    if tensor.rank() == 2:
        rows, cols = tensor.shape
        return Tensor([[tensor.data[i][j] for i in range(rows)] for j in range(cols)])
    axes = list(reversed(range(tensor.rank())))
    return permute(tensor, axes)


def permute(tensor, axes):
    tensor = ensure_tensor(tensor)
    if isinstance(axes, Tensor):
        axes = axes.data
    axes = [int(raw_number(x)) for x in axes]
    if sorted(axes) != list(range(tensor.rank())):
        raise RuntimeErrorWithHint("bad permutation axes")
    new_shape = tuple(tensor.shape[i] for i in axes)
    flat_items = {}

    def collect(data, prefix):
        if not isinstance(data, list):
            flat_items[tuple(prefix)] = data
            return
        for i, item in enumerate(data):
            collect(item, prefix + [i])

    collect(tensor.data, [])

    def build(prefix):
        if len(prefix) == len(new_shape):
            old_index = [0] * len(axes)
            for new_axis, old_axis in enumerate(axes):
                old_index[old_axis] = prefix[new_axis]
            return flat_items[tuple(old_index)]
        axis = len(prefix)
        return [build(prefix + [i]) for i in range(new_shape[axis])]

    return Tensor(build([]))


def inverse(value):
    tensor = ensure_tensor(value)
    if tensor.rank() != 2 or tensor.shape[0] != tensor.shape[1]:
        raise RuntimeErrorWithHint("inverse expects a square matrix")
    n = tensor.shape[0]
    mat = [[float(raw_number(x)) for x in row] for row in tensor.data]
    aug = [mat[i] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise RuntimeErrorWithHint("matrix is singular")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        base = aug[col][col]
        aug[col] = [x / base for x in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            aug[row] = [a - factor * b for a, b in zip(aug[row], aug[col])]
    return Tensor([row[n:] for row in aug])


def determinant(value):
    tensor = ensure_tensor(value)
    if tensor.rank() != 2 or tensor.shape[0] != tensor.shape[1]:
        raise RuntimeErrorWithHint("det expects a square matrix")
    mat = [[float(raw_number(x)) for x in row] for row in tensor.data]
    n = tensor.shape[0]
    det_value = 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            return 0
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
            det_value *= -1
        det_value *= mat[col][col]
        base = mat[col][col]
        for row in range(col + 1, n):
            factor = mat[row][col] / base
            for c in range(col, n):
                mat[row][c] -= factor * mat[col][c]
    return det_value


def tensor_sum(value):
    if isinstance(value, SparseMatrix):
        return sum(value.entries.values())
    if isinstance(value, Tensor):
        return sum(value.flat())
    return value


def tensor_shape(value):
    if isinstance(value, SparseMatrix):
        return Tensor(list(value.shape))
    if isinstance(value, Tensor):
        return Tensor(list(value.shape))
    return Tensor([])


def index_value(value, indices):
    current = ensure_tensor(value).data if isinstance(value, Tensor) else value

    def apply(data, remaining):
        if not remaining:
            return data
        index = remaining[0]
        rest = remaining[1:]
        if isinstance(index, slice):
            if not isinstance(data, list):
                raise RuntimeErrorWithHint("cannot slice scalar")
            return [apply(item, rest) for item in data[index]]
        return apply(data[int(raw_number(index))], rest)

    current = apply(current, indices)
    return Tensor(current) if isinstance(current, list) else current


class ADScalar:
    def __init__(self, value, parents=(), backward=None, name=None):
        self.value = float(value)
        self.grad = 0.0
        self.parents = tuple(parents)
        self._backward = backward or (lambda: None)
        self.name = name

    def __add__(self, other):
        other = to_ad(other)
        out = ADScalar(self.value + other.value, (self, other))

        def backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward
        return out

    __radd__ = __add__

    def __sub__(self, other):
        other = to_ad(other)
        out = ADScalar(self.value - other.value, (self, other))

        def backward():
            self.grad += out.grad
            other.grad -= out.grad

        out._backward = backward
        return out

    def __rsub__(self, other):
        return to_ad(other).__sub__(self)

    def __mul__(self, other):
        other = to_ad(other)
        out = ADScalar(self.value * other.value, (self, other))

        def backward():
            self.grad += other.value * out.grad
            other.grad += self.value * out.grad

        out._backward = backward
        return out

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = to_ad(other)
        out = ADScalar(self.value / other.value, (self, other))

        def backward():
            self.grad += out.grad / other.value
            other.grad -= self.value * out.grad / (other.value**2)

        out._backward = backward
        return out

    def __rtruediv__(self, other):
        return to_ad(other).__truediv__(self)

    def __pow__(self, other):
        other = to_ad(other)
        out = ADScalar(self.value**other.value, (self, other))

        def backward():
            self.grad += other.value * (self.value ** (other.value - 1)) * out.grad
            if self.value > 0:
                other.grad += out.value * math.log(self.value) * out.grad

        out._backward = backward
        return out

    def __neg__(self):
        out = ADScalar(-self.value, (self,))

        def backward():
            self.grad -= out.grad

        out._backward = backward
        return out


def to_ad(value):
    return value if isinstance(value, ADScalar) else ADScalar(value)


def ad_variable(value, name=None):
    """Create a differentiable variable. Scalars become an ADScalar; vectors and
    matrices become a Tensor whose every element is an independent ADScalar."""
    if isinstance(value, Tensor):
        return map_nested(lambda x: ADScalar(raw_number(x)), value)
    if isinstance(value, list):
        return map_nested(lambda x: ADScalar(raw_number(x)), Tensor(value))
    return ADScalar(raw_number(value), name=name)


def ad_value(value):
    """Strip the autodiff wrapper, returning plain numbers / tensors of numbers."""
    if isinstance(value, ADScalar):
        return value.value
    if isinstance(value, Tensor):
        return map_nested(lambda x: x.value if isinstance(x, ADScalar) else x, value)
    return value


def ad_sin(value):
    value = to_ad(value) if isinstance(value, ADScalar) else value
    if not isinstance(value, ADScalar):
        return math.sin(raw_number(value))
    out = ADScalar(math.sin(value.value), (value,))

    def backward():
        value.grad += math.cos(value.value) * out.grad

    out._backward = backward
    return out


def ad_cos(value):
    value = to_ad(value) if isinstance(value, ADScalar) else value
    if not isinstance(value, ADScalar):
        return math.cos(raw_number(value))
    out = ADScalar(math.cos(value.value), (value,))

    def backward():
        value.grad -= math.sin(value.value) * out.grad

    out._backward = backward
    return out


def ad_exp(value):
    value = to_ad(value) if isinstance(value, ADScalar) else value
    if not isinstance(value, ADScalar):
        return math.exp(raw_number(value))
    out = ADScalar(math.exp(value.value), (value,))

    def backward():
        value.grad += out.value * out.grad

    out._backward = backward
    return out


def ad_log(value):
    value = to_ad(value) if isinstance(value, ADScalar) else value
    if not isinstance(value, ADScalar):
        return math.log(raw_number(value))
    out = ADScalar(math.log(value.value), (value,))

    def backward():
        value.grad += out.grad / value.value

    out._backward = backward
    return out


def grad(output, variable):
    """Reverse-mode gradient of a scalar `output` w.r.t. `variable`.

    `variable` may be a single ADScalar (returns a scalar) or a Tensor of
    ADScalar (returns a Tensor of the same shape holding each partial)."""
    if not isinstance(output, ADScalar):
        raise RuntimeErrorWithHint("grad expects a scalar output, e.g. grad(loss, x)")
    visited = set()
    topo = []

    def build(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        for parent in node.parents:
            build(parent)
        topo.append(node)

    build(output)
    for node in topo:
        node.grad = 0.0
    output.grad = 1.0
    for node in reversed(topo):
        node._backward()

    if isinstance(variable, ADScalar):
        return variable.grad
    if isinstance(variable, Tensor):
        return map_nested(lambda x: x.grad if isinstance(x, ADScalar) else 0.0, variable)
    raise RuntimeErrorWithHint("grad expects grad(scalar_expr, variable_or_tensor)")


def write_svg(path, content):
    resolved = resolve_output_path(path)
    directory = os.path.dirname(os.path.abspath(resolved))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(resolved, "w", encoding="utf-8") as f:
        f.write(content)
    return resolved


def plot_svg(*args):
    if len(args) == 2:
        y, path = args
        ys = vector_numbers(y)
        xs = list(range(len(ys)))
    elif len(args) == 3:
        x, y, path = args
        xs = vector_numbers(x)
        ys = vector_numbers(y)
    else:
        raise RuntimeErrorWithHint("plot expects plot(y, path) or plot(x, y, path)")
    if not isinstance(path, str):
        raise RuntimeErrorWithHint("plot path must be a string")
    if len(xs) != len(ys):
        raise RuntimeErrorWithHint("x and y must have same length")
    width, height, margin = 720, 420, 42
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if min_x == max_x:
        max_x += 1
    if min_y == max_y:
        max_y += 1

    def sx(x):
        return margin + (x - min_x) / (max_x - min_x) * (width - 2 * margin)

    def sy(y):
        return height - margin - (y - min_y) / (max_y - min_y) * (height - 2 * margin)

    points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(xs, ys))
    circles = "\n".join(
        f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="3" fill="#2563eb" />'
        for x, y in zip(xs, ys)
    )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#444"/>
<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#444"/>
<polyline points="{points}" fill="none" stroke="#2563eb" stroke-width="2"/>
{circles}
<text x="{margin}" y="24" font-family="Arial" font-size="14" fill="#111">VectorCilly plot</text>
</svg>'''
    return write_svg(path, svg)


def imshow_svg(matrix, path):
    tensor = ensure_tensor(matrix)
    if tensor.rank() != 2:
        raise RuntimeErrorWithHint("imshow expects a matrix")
    if not isinstance(path, str):
        raise RuntimeErrorWithHint("imshow path must be a string")
    rows, cols = tensor.shape
    values = [float(raw_number(v)) for v in tensor.flat()]
    lo, hi = min(values), max(values)
    if lo == hi:
        hi = lo + 1
    cell = 36
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols*cell}" height="{rows*cell}" viewBox="0 0 {cols*cell} {rows*cell}">'
    ]
    for i, row in enumerate(tensor.data):
        for j, value in enumerate(row):
            ratio = (float(raw_number(value)) - lo) / (hi - lo)
            r = int(37 + ratio * 210)
            g = int(99 + ratio * 80)
            b = int(235 - ratio * 190)
            parts.append(
                f'<rect x="{j*cell}" y="{i*cell}" width="{cell}" height="{cell}" fill="rgb({r},{g},{b})"/>'
            )
    parts.append("</svg>")
    return write_svg(path, "\n".join(parts))


def vector_numbers(value):
    tensor = ensure_tensor(value)
    if tensor.rank() != 1:
        raise RuntimeErrorWithHint("expect vector")
    return [float(raw_number(x)) for x in tensor.data]


def tensor_from_literal(rows):
    evaluated_rows = rows
    if len(evaluated_rows) == 1:
        row = evaluated_rows[0]
        if all(isinstance(item, Tensor) for item in row):
            return Tensor([item.data for item in row])
        return Tensor(row)
    normalized = []
    for row in evaluated_rows:
        normalized_row = []
        for item in row:
            if isinstance(item, Tensor):
                if item.rank() == 1:
                    normalized_row.extend(item.data)
                else:
                    normalized_row.append(item.data)
            else:
                normalized_row.append(item)
        normalized.append(normalized_row)
    return Tensor(normalized)
