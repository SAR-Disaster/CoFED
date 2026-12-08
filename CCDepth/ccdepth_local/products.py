import numpy as np
from .grid import row_distances

FORMAT_VERSION = 3
PRODUCTS = {
    "CCDepth_WSE.tif": ("float32", -9999),
    "CCDepth.tif": ("float32", -9999),
    "CCDepth_WSE_gradient_solved.tif": ("float32", -9999),
}


def gradient_loop(S, neighbors, dx, dy):
    n = len(S)
    g = np.zeros(n, np.float64)
    valid = np.zeros(n, np.bool_)
    for i in range(n):
        for axis in range(2):
            plus = neighbors[i, 4 if axis == 0 else 6]
            minus = neighbors[i, 3 if axis == 0 else 1]
            distance = dx[i] if axis == 0 else dy[i]
            if plus >= 0 or minus >= 0:
                if plus >= 0 and minus >= 0:
                    v = (S[plus] - S[minus]) / (2 * distance)
                elif plus >= 0:
                    v = (S[plus] - S[i]) / distance
                else:
                    v = (S[i] - S[minus]) / distance
                g[i] += v * v
                valid[i] = True
        g[i] = np.sqrt(g[i])
    return g, valid


def build_products(result, model, grid, p, gradient_backend=None):
    n = len(model.dem)
    out = {
        name: np.full(n, nodata, dtype=dtype)
        for name, (dtype, nodata) in PRODUCTS.items()
    }
    if result.state.status in (3, 4) and result.audit["passed"]:
        depth = result.S - model.dem
        valid = depth > p.minDepth
        out["CCDepth_WSE.tif"][:] = result.S
        out["CCDepth.tif"][valid] = depth[valid]
        t = model.topology
        dx = row_distances(grid, t.rows, 1, 0)
        dy = row_distances(grid, t.rows, 0, 1)
        grad, valid_gradient = (gradient_backend or gradient_loop)(
            result.S, t.neighbors, dx, dy
        )
        out["CCDepth_WSE_gradient_solved.tif"][valid_gradient] = grad[valid_gradient]
    return out
