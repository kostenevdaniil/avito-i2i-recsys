"""Рандомизированный усечённый SVD для разреженных user-item матриц на CPU или CUDA."""
import gc
import numpy as np
from src import config


def _fit(cp, x, factors):
    xt = x.T.tocsr()
    rng = cp.random.RandomState(42)
    width = min(factors + 10, *x.shape)
    q = rng.standard_normal((x.shape[0], width)).astype(cp.float32) if cp is np else rng.standard_normal((x.shape[0], width), dtype=cp.float32)
    for step in range(5):
        v = cp.linalg.qr(xt @ q, mode="reduced")[0]
        q = cp.linalg.qr(x @ v, mode="reduced")[0]
        if cp is not np:
            cp.cuda.Stream.null.synchronize()
        print(f"{config.DEVICE} SVD iteration {step + 1}/5", flush=True)
    v = cp.linalg.qr(xt @ q, mode="reduced")[0]
    del q, xt
    # Factor the tall projected matrix via its small triangular QR factor.
    r = cp.linalg.qr(x @ v, mode="r")
    _, _, vh = cp.linalg.svd(r, full_matrices=False)
    items = cp.ascontiguousarray(v @ vh[:factors].T)
    users = x @ items
    if not bool(cp.isfinite(users).all() & cp.isfinite(items).all()):
        raise ArithmeticError("Non-finite SVD factors")
    if cp is np:
        return users, items
    return cp.asnumpy(users), cp.asnumpy(items)


def fit_svd(matrix, factors):
    if config.DEVICE == "cpu":
        return _fit(np, matrix.tocsr(), factors)
    import cupy as cp
    import cupyx
    from cupyx.scipy.sparse import csr_matrix
    with cp.cuda.Device(config.GPU_ID), cupyx.errstate(linalg="raise"):
        try:
            return _fit(cp, csr_matrix(matrix), factors)
        finally:
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
