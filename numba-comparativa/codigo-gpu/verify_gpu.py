import time
import jax
import jax.numpy as jnp
print("JAX:", jax.__version__)
print("devices:", jax.devices())
key = jax.random.key(0)
x = jax.random.normal(key, (4096, 4096), dtype=jnp.float32)
# warmup + medida
y = jnp.matmul(x, x).block_until_ready()
t0 = time.time()
for _ in range(5):
    y = jnp.matmul(x, x).block_until_ready()
dt = (time.time() - t0) / 5
print(f"JAX matmul 4096x4096 float32: {dt*1000:.1f} ms (promedio 5)")
print("checksum:", float(jnp.sum(y)))

import cupy as cp
print("CuPy:", cp.__version__)
print("CuPy device count:", cp.cuda.runtime.getDeviceCount())
print("CuPy device:", cp.cuda.runtime.getDeviceProperties(0)["name"])
a = cp.random.randn(4096, 4096, dtype=cp.float32)
b = cp.random.randn(4096, 4096, dtype=cp.float32)
c = cp.matmul(a, b)
cp.cuda.Stream.null.synchronize()
t0 = time.time()
for _ in range(5):
    c = cp.matmul(a, b)
cp.cuda.Stream.null.synchronize()
dt = (time.time() - t0) / 5
print(f"CuPy matmul 4096x4096 float32: {dt*1000:.1f} ms (promedio 5)")
print("checksum:", float(cp.sum(c)))
