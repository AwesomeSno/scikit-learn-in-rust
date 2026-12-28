"""Dense and sparse row inputs shared by estimators."""
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


class _SparseRows(Protocol):
    """Allow sparse matrices and arrays without requiring SciPy at import time."""
    @property
    def shape(self) -> tuple[int, ...]: ...

    def tocsr(self) -> object: ...


class _CSR(_SparseRows, Protocol):
    @property
    def format(self) -> Literal["csr"]: ...

    @property
    def nnz(self) -> int: ...

    def toarray(self) -> NDArray[np.generic]: ...


_Rows = ArrayLike | _SparseRows
_DenseOrCSR = NDArray[np.generic] | _CSR
