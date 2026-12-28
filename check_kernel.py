"""Compare the Metal delta update to an independent dense state calculation."""

import mlx.core as mx
import numpy as np
from earshot.native import delta

rng = np.random.default_rng(12)
n = 37
q, k, v = rng.standard_normal((3, n, 16, 128), dtype=np.float32)
k /= np.linalg.norm(k, axis=-1, keepdims=True)
decay, beta = rng.random((2, n, 16), dtype=np.float32)
state = np.zeros((16, 128, 128), dtype=np.float64)
expected = []
for t in range(n):
    state *= decay[t, :, None, None]
    error = v[t] - (state @ k[t, :, :, None]).squeeze(-1)
    state += beta[t, :, None, None] * error[:, :, None] * k[t, :, None, :]
    expected.append((state @ q[t, :, :, None]).squeeze(-1))
(actual,) = delta(
    inputs=list(map(mx.array, (q, k, v, decay, beta))),
    output_shapes=[v.shape],
    output_dtypes=[mx.float32],
    grid=(2048 * 32, 1, 1),
    threadgroup=(32, 1, 1),
)
np.testing.assert_allclose(np.array(actual), expected, atol=1e-5, rtol=1e-5)
print("Metal recurrence matches NumPy")
