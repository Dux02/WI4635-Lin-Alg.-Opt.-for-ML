"""
WI4635 - Linear Algebra and Optimization for Machine Learning (2026/2027)
Project 2, Exercise 3: Fourier Features for High-Frequency Fitting

Implements from scratch in double precision (float64) using NumPy:
  - Shallow ReLU neural network (supporting both scalar x and vector phi(x) inputs)
  - Exact analytic backpropagation and full-batch gradient descent (GD)
  - Finite-difference gradient verification
  - Exercise 3(a): Increasing target frequency nu in {1, 4, 16, 64} with scalar input x
  - Exercise 3(b): Random Fourier input features phi(x) with identical GD settings
  - Diagnostic controls isolating extra parameter count vs. spectral support
  - Initial NTK spectrum comparison (connecting Exercise 3 to Exercise 2)
  - Dense matrix-scaling benchmarks (matmul, Cholesky, LU solve, explicit inv)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DTYPE = np.float64

# ---------------------------------------------------------------------------
# Experiment configuration (fixed across all Exercise 3 comparisons)
# ---------------------------------------------------------------------------
SEED = 7
N_TRAIN = 513          # Uniform grid on [-1, 1], spacing dx = 1/256 (8 intervals/period at nu=64)
N_TEST = 2048          # Disjoint cell-centered grid on (-1, 1), spacing 1/1024 (4x denser)
HIDDEN_WIDTH = 128     # k
NUM_FREQS = 128        # m (oversamples [0, 72] by 1.78x above Beurling-Nyquist density 1/unit)
FREQ_UPPER = 72.0      # Continuous Uniform(0, 72): covers nu in {1, 4, 16, 64} with margin
TARGET_NUS = (1, 4, 16, 64)
MSE_THRESHOLD = 1e-2   # Chosen before comparisons (>98% variance explained; zero-pred MSE = 0.5)
LEARNING_RATE = 0.35   # Single shared learning rate; oscillation-free across all runs
N_STEPS = 2500         # Fixed full-batch GD update budget


# ---------------------------------------------------------------------------
# Core neural network, Fourier features, analytic gradients, and GD
# ---------------------------------------------------------------------------
def make_grids(n_train: int = N_TRAIN, n_test: int = N_TEST) -> tuple[np.ndarray, np.ndarray]:
    """Create training grid (with endpoints) and strictly disjoint denser test grid."""
    x_train = np.linspace(-1.0, 1.0, n_train, dtype=DTYPE)
    # Cell-centered test points: odd multiples of 1/2048, guaranteed disjoint from i/256
    x_test = -1.0 + (2.0 * np.arange(n_test, dtype=DTYPE) + 1.0) / n_test
    assert np.intersect1d(x_train, x_test).size == 0, "Train and test grids must be disjoint!"
    return x_train, x_test


def fourier_features(x: np.ndarray, omegas: np.ndarray) -> np.ndarray:
    """
    Map scalar inputs x (N,) to 2m + 1 random Fourier features:
        phi(x) = (1 / sqrt(m + 1)) * [x, cos(w_1 pi x), sin(w_1 pi x), ...,
                                         cos(w_m pi x), sin(w_m pi x)]^T
    """
    m = omegas.shape[0]
    angles = np.pi * x[:, None] * omegas[None, :]  # (N, m)
    Phi = np.empty((x.shape[0], 2 * m + 1), dtype=DTYPE)
    Phi[:, 0] = x
    Phi[:, 1::2] = np.cos(angles)
    Phi[:, 2::2] = np.sin(angles)
    Phi /= np.sqrt(m + 1.0)
    return Phi


def forward(
    X: np.ndarray,
    a: np.ndarray,
    B: np.ndarray,
    c: np.ndarray,
    d: np.float64,
) -> np.ndarray:
    """
    Evaluate NN_theta(X) = d + (1 / sqrt(k)) * sum_j a_j * max(0, X @ b_j + c_j).
    X: (N, D), a: (k,), B: (D, k), c: (k,), d: scalar float64.
    """
    k = a.shape[0]
    Z = X @ B + c
    H = np.maximum(0.0, Z)
    return d + (H @ a) / np.sqrt(k)


def loss_and_grads(
    X: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    B: np.ndarray,
    c: np.ndarray,
    d: np.float64,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.float64]:
    """Compute MSE loss and exact analytic gradients for all parameters (a, B, c, d)."""
    N = X.shape[0]
    k = a.shape[0]
    inv_sqrt_k = 1.0 / np.sqrt(k)

    Z = X @ B + c
    mask = Z > 0.0
    H = np.where(mask, Z, 0.0)
    y_hat = d + (H @ a) * inv_sqrt_k

    r = y_hat - y
    loss = float(np.dot(r, r) / N)

    dr = (2.0 / N) * r
    grad_d = DTYPE(np.sum(dr))
    grad_a = (H.T @ dr) * inv_sqrt_k

    dZ = (dr[:, None] * (a * inv_sqrt_k)[None, :]) * mask
    grad_c = np.sum(dZ, axis=0)
    grad_B = X.T @ dZ
    return loss, grad_a, grad_B, grad_c, grad_d


def verify_gradients() -> dict[str, float]:
    """Check analytic gradients against central finite differences in float64."""
    rng = np.random.default_rng(123)
    N, D, k = 15, 7, 10
    X = rng.standard_normal((N, D)).astype(DTYPE)
    y = rng.standard_normal(N).astype(DTYPE)
    a = rng.standard_normal(k).astype(DTYPE)
    B = rng.standard_normal((D, k)).astype(DTYPE)
    c = rng.standard_normal(k).astype(DTYPE)
    d = DTYPE(0.25)

    _, ga, gB, gc, gd = loss_and_grads(X, y, a, B, c, d)
    eps = 1e-7

    def fd_scalar(val_fn):
        return (val_fn(eps) - val_fn(-eps)) / (2.0 * eps)

    err_d = abs(float(gd) - fd_scalar(lambda h: loss_and_grads(X, y, a, B, c, d + h)[0]))

    num_ga = np.empty_like(a)
    for j in range(k):
        def f_a(h, idx=j):
            ap = a.copy()
            ap[idx] += h
            return loss_and_grads(X, y, ap, B, c, d)[0]
        num_ga[j] = fd_scalar(f_a)
    err_a = float(np.max(np.abs(ga - num_ga)))

    num_gc = np.empty_like(c)
    for j in range(k):
        def f_c(h, idx=j):
            cp = c.copy()
            cp[idx] += h
            return loss_and_grads(X, y, a, B, cp, d)[0]
        num_gc[j] = fd_scalar(f_c)
    err_c = float(np.max(np.abs(gc - num_gc)))

    num_gB = np.empty_like(B)
    for row in range(D):
        for col in range(k):
            def f_B(h, r=row, j=col):
                Bp = B.copy()
                Bp[r, j] += h
                return loss_and_grads(X, y, a, Bp, c, d)[0]
            num_gB[row, col] = fd_scalar(f_B)
    err_B = float(np.max(np.abs(gB - num_gB)))

    errors = {"a": err_a, "B": err_B, "c": err_c, "d": err_d}
    assert max(errors.values()) < 1e-7, f"Gradient check failed: {errors}"
    return errors


def train_full_batch_gd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    a0: np.ndarray,
    B0: np.ndarray,
    c0: np.ndarray,
    d0: np.float64,
    lr: float = LEARNING_RATE,
    n_steps: int = N_STEPS,
) -> dict:
    """
    Full-batch gradient descent with preallocated work buffers and contiguous X^T
    for cache-friendly BLAS GEMM execution in float64.
    """
    N, D = X_train.shape
    k = a0.shape[0]
    inv_sqrt_k = 1.0 / np.sqrt(k)
    two_over_N = 2.0 / N

    X_c = np.ascontiguousarray(X_train, dtype=DTYPE)
    XT_c = np.ascontiguousarray(X_train.T, dtype=DTYPE)

    a = a0.copy()
    B = np.ascontiguousarray(B0.copy(), dtype=DTYPE)
    c = c0.copy()
    d = DTYPE(d0)

    # Preallocated work buffers avoid 3 * O(N*k) heap allocations per step
    Z = np.empty((N, k), dtype=DTYPE)
    H = np.empty((N, k), dtype=DTYPE)
    dZ = np.empty((N, k), dtype=DTYPE)
    grad_B = np.empty((D, k), dtype=DTYPE)
    train_losses = np.empty(n_steps + 1, dtype=DTYPE)

    t0 = time.perf_counter()
    for step in range(n_steps):
        # Forward pass
        np.matmul(X_c, B, out=Z)
        Z += c
        np.maximum(Z, 0.0, out=H)
        y_hat = d + (H @ a) * inv_sqrt_k

        # MSE loss and residual
        r = y_hat - y_train
        train_losses[step] = np.dot(r, r) / N

        # Analytic backward pass
        dr = two_over_N * r
        grad_d = np.sum(dr)
        grad_a = (H.T @ dr) * inv_sqrt_k

        np.multiply(dr[:, None], a * inv_sqrt_k, out=dZ)
        dZ *= (Z > 0.0)

        grad_c = np.sum(dZ, axis=0)
        np.matmul(XT_c, dZ, out=grad_B)

        # Full-batch GD update
        a -= lr * grad_a
        B -= lr * grad_B
        c -= lr * grad_c
        d -= lr * grad_d

    elapsed = time.perf_counter() - t0
    y_train_pred = forward(X_c, a, B, c, d)
    train_losses[n_steps] = np.mean((y_train_pred - y_train) ** 2)

    y_test_pred = forward(X_test, a, B, c, d)
    test_mse = float(np.mean((y_test_pred - y_test) ** 2))

    # Step when training MSE first drops below threshold (if ever)
    below = np.flatnonzero(train_losses <= MSE_THRESHOLD)
    first_step_below = int(below[0]) if below.size > 0 else None

    return {
        "a": a,
        "B": B,
        "c": c,
        "d": d,
        "train_losses": train_losses,
        "final_train_mse": float(train_losses[-1]),
        "final_test_mse": test_mse,
        "max_loss_increase": float(np.max(np.diff(train_losses))),
        "y_test_pred": y_test_pred,
        "first_step_below_threshold": first_step_below,
        "elapsed_sec": elapsed,
    }


def compute_ntk_eigenvalues(
    X: np.ndarray,
    a: np.ndarray,
    B: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """
    Compute the empirical Neural Tangent Kernel K0 = J(theta_0) J(theta_0)^T
    directly via structured inner products (without materializing the full N x P
    Jacobian when P is large!):
        K0 = K_d + K_a + K_c + K_B
           = 11^T
             + (1/k) H H^T
             + (1/k) (M diag(a^2) M^T)
             + (1/k) (X X^T) * (M diag(a^2) M^T)
    where M_{ij} = 1_{Z_{ij} > 0} and * is the Hadamard (elementwise) product.
    Returns eigenvalues sorted in descending order.
    """
    k = a.shape[0]
    Z = X @ B + c
    M = (Z > 0.0).astype(DTYPE)
    H = np.where(Z > 0.0, Z, 0.0)

    Ma = M * a[None, :]  # (N, k)
    K_active = (Ma @ Ma.T) / k  # (N, N)
    K_d = np.ones((X.shape[0], X.shape[0]), dtype=DTYPE)
    K_a = (H @ H.T) / k
    K_c = K_active
    K_B = (X @ X.T) * K_active

    K0 = K_d + K_a + K_c + K_B
    eigvals = np.linalg.eigvalsh(K0)
    return eigvals[::-1]


def run_matrix_scaling_benchmark() -> list[dict]:
    """Benchmark dense float64 linear-algebra operations up to 9,000,000 entries."""
    # Warm up BLAS / LAPACK thread pool so small-N timings reflect compute, not init overhead
    _w = np.eye(64, dtype=DTYPE)
    _ = _w @ _w
    _ = np.linalg.cholesky(_w)
    _ = np.linalg.solve(_w, np.ones(64, dtype=DTYPE))
    _ = np.linalg.inv(_w)

    sizes = [128, 250, 513, 1000, 1500, 2000, 3000]
    records = []
    for n in sizes:
        rng = np.random.default_rng(0)
        A = rng.standard_normal((n, n))
        b = rng.standard_normal(n)

        t0 = time.perf_counter()
        K = (A.T @ A) / n + np.eye(n)
        t_matmul = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = np.linalg.cholesky(K)
        t_chol = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = np.linalg.solve(K, b)
        t_solve = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = np.linalg.inv(K)
        t_inv = time.perf_counter() - t0

        records.append({
            "N": n,
            "entries": n * n,
            "memory_mb": (n * n * 8) / (1024 ** 2),
            "matmul_ms": t_matmul * 1e3,
            "cholesky_ms": t_chol * 1e3,
            "solve_ms": t_solve * 1e3,
            "inv_ms": t_inv * 1e3,
        })
    return records


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def save_plots(
    img_dir: Path,
    x_test: np.ndarray,
    omegas: np.ndarray,
    scalar_results: dict[int, dict],
    ff_results: dict[int, dict],
    wide_results: dict[int, dict],
    lowband_results: dict[int, dict],
    ntk_scalar: np.ndarray,
    ntk_ff: np.ndarray,
    scaling_records: list[dict],
) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })

    # 1. Training loss curves (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey=True, layout="constrained")
    steps = np.arange(N_STEPS + 1)
    for ax, nu in zip(axes.flat, TARGET_NUS):
        ax.semilogy(steps, scalar_results[nu]["train_losses"], label="Scalar input $x$", color="#1f77b4", lw=1.8)
        ax.semilogy(steps, ff_results[nu]["train_losses"], label="Fourier features $\\phi(x)$", color="#d95f02", lw=1.8)
        ax.axhline(MSE_THRESHOLD, color="black", ls="--", lw=1.1, label=f"Threshold ({MSE_THRESHOLD:.0e})")
        ax.axhline(0.5, color="gray", ls=":", lw=1.0, label="Zero-prediction MSE (0.5)")
        ax.set_title(f"$g_{{{nu}}}(x) = \\sin({nu}\\pi x)$")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_ylim(1e-5, 2.0)
    axes[1, 0].set_xlabel("GD update step")
    axes[1, 1].set_xlabel("GD update step")
    axes[0, 0].set_ylabel("Training MSE (log scale)")
    axes[1, 0].set_ylabel("Training MSE (log scale)")
    axes[0, 0].legend(loc="lower left", framealpha=0.9)
    fig.suptitle("Exercise 3: Training Loss Comparison (Scalar Input vs. Random Fourier Features)", fontsize=12)
    fig.savefig(img_dir / "loss_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Final fits on denser test grid (zoomed for high frequencies)
    zoom_windows = {
        1: (-1.0, 1.0),
        4: (-1.0, 1.0),
        16: (0.0, 0.5),     # 4 full periods
        64: (0.0, 0.125),   # 4 full periods
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained")
    for ax, nu in zip(axes.flat, TARGET_NUS):
        xmin, xmax = zoom_windows[nu]
        mask = (x_test >= xmin) & (x_test <= xmax)
        xm = x_test[mask]
        ym = np.sin(nu * np.pi * xm)
        ax.plot(xm, ym, color="black", lw=2.0, label="Target $g_\\nu(x)$", zorder=2)
        ax.plot(
            xm,
            scalar_results[nu]["y_test_pred"][mask],
            color="#1f77b4",
            lw=1.6,
            ls="--",
            label=f"Scalar (MSE={scalar_results[nu]['final_test_mse']:.2e})",
            zorder=3,
        )
        ax.plot(
            xm,
            ff_results[nu]["y_test_pred"][mask],
            color="#d95f02",
            lw=1.5,
            alpha=0.9,
            label=f"Fourier (MSE={ff_results[nu]['final_test_mse']:.2e})",
            zorder=4,
        )
        zoom_note = "full domain" if (xmin == -1.0 and xmax == 1.0) else f"zoomed to [{xmin}, {xmax}]"
        ax.set_title(f"$\\nu = {nu}$ ({zoom_note})")
        ax.set_ylim(-1.2, 1.58)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    fig.suptitle("Exercise 3: Final Predictions on Disjoint Denser Test Grid ($N_{\\mathrm{test}} = 2048$)", fontsize=12)
    fig.savefig(img_dir / "final_fits.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Test MSE summary bar chart (including controls isolating parameters vs. spectral support)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), layout="constrained")
    x_pos = np.arange(len(TARGET_NUS))
    w = 0.20

    s_vals = [scalar_results[nu]["final_test_mse"] for nu in TARGET_NUS]
    wide_vals = [wide_results[nu]["final_test_mse"] for nu in TARGET_NUS]
    low_vals = [lowband_results[nu]["final_test_mse"] for nu in TARGET_NUS]
    ff_vals = [ff_results[nu]["final_test_mse"] for nu in TARGET_NUS]

    ax.bar(x_pos - 1.5 * w, s_vals, w, color="#1f77b4", label="Scalar $x$ ($k=128$, 385 params)")
    ax.bar(x_pos - 0.5 * w, wide_vals, w, color="#6baed6", label="Control 1: Wide scalar ($k=1024$, 3,073 params)")
    ax.bar(x_pos + 0.5 * w, low_vals, w, color="#7570b3", label="Control 2: Low-band FF $\\omega\\sim U(0,8)$ (33,153 params)")
    ax.bar(x_pos + 1.5 * w, ff_vals, w, color="#d95f02", label="Fourier $\\phi(x)$ $\\omega\\sim U(0,72)$ (33,153 params)")

    ax.axhline(MSE_THRESHOLD, color="black", ls="--", lw=1.3, label="Accuracy threshold ($10^{-2}$)")
    ax.axhline(0.5, color="gray", ls=":", lw=1.1, label="Zero-prediction MSE (0.5)")
    ax.set_yscale("log")
    ax.set_ylim(5e-7, 2.0)
    ax.set_xticks(x_pos, [f"$\\nu = {nu}$" for nu in TARGET_NUS])
    ax.set_ylabel("Final Test MSE (log scale)")
    ax.set_title("Test MSE Across Target Frequencies and Ablation Controls", pad=68)
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=8.5,
        framealpha=0.95,
    )
    fig.savefig(img_dir / "test_mse_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Drawn frequency distribution & Initial NTK spectrum
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")

    ax1.hist(omegas, bins=18, range=(0.0, FREQ_UPPER), color="#d95f02", alpha=0.65, edgecolor="white")
    ax1.plot(omegas, np.full_like(omegas, -0.45), "|", color="black", ms=8, alpha=0.65, label="Drawn $\\omega_r$")
    for nu in TARGET_NUS:
        ax1.axvline(nu, color="#1f77b4", ls="--", lw=1.4)
        ax1.text(nu + 0.8, 12.2, f"$\\nu={nu}$", color="#1f77b4", fontsize=8.5, rotation=90, va="top")
    ax1.set_xlim(0.0, FREQ_UPPER + 2.0)
    ax1.set_ylim(-1.0, 13.5)
    ax1.set_xlabel("Frequency $\\omega_r$")
    ax1.set_ylabel("Count")
    ax1.set_title(f"Sampled Frequencies: $m={NUM_FREQS}$, $\\omega_r \\sim \\mathrm{{Uniform}}(0, {int(FREQ_UPPER)})$")
    ax1.grid(axis="y", alpha=0.25)

    idx = np.arange(1, len(ntk_scalar) + 1)
    ax2.loglog(idx, np.maximum(ntk_scalar, 1e-16), color="#1f77b4", lw=1.8, label="Scalar input $x$")
    ax2.loglog(idx, np.maximum(ntk_ff, 1e-16), color="#d95f02", lw=1.8, label="Fourier features $\\phi(x)$")
    ax2.set_xlabel("Eigenvalue index $i$")
    ax2.set_ylabel("NTK eigenvalue $\\lambda_i(K_0)$")
    ax2.set_title("Initial Empirical NTK Spectrum ($513 \\times 513$)")
    ax2.set_ylim(1e-6, 1e4)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left")

    fig.savefig(img_dir / "frequency_and_ntk_spectrum.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 5. Dense matrix scaling benchmark (1M+ entries, inv vs solve vs cholesky)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    ns = np.array([r["N"] for r in scaling_records], dtype=float)
    ax1.loglog(ns, [r["inv_ms"] for r in scaling_records], "o-", color="#d62728", lw=1.8, label="Explicit inverse inv(K) ($\\sim 2N^3$)")
    ax1.loglog(ns, [r["matmul_ms"] for r in scaling_records], "s-", color="#ff7f0e", lw=1.8, label="Matmul A.T @ A ($\\sim 2N^3$)")
    ax1.loglog(ns, [r["solve_ms"] for r in scaling_records], "^-", color="#1f77b4", lw=1.8, label="LU solve solve(K, b) ($\\sim \\frac{2}{3}N^3$)")
    ax1.loglog(ns, [r["cholesky_ms"] for r in scaling_records], "d-", color="#2ca02c", lw=1.8, label="Cholesky cholesky(K) ($\\sim \\frac{1}{3}N^3$)")

    # Reference O(N^3) slope anchored at N=1000
    ref_n = np.array([500.0, 3000.0])
    ref_t = scaling_records[3]["inv_ms"] * (ref_n / 1000.0) ** 3
    ax1.loglog(ref_n, ref_t, "k--", lw=1.2, alpha=0.7, label="$\\mathcal{O}(N^3)$ slope")
    ax1.axvline(1000, color="gray", ls=":", lw=1.1)
    ax1.text(1050, 1.8, "$10^6$ entries\n($N=1000$)", fontsize=8.5, color="gray")
    ax1.set_xticks([128, 250, 513, 1000, 2000, 3000])
    ax1.set_xticklabels(["128", "250", "513", "1000", "2000", "3000"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlabel("Matrix dimension $N$ (dense $N \\times N$, float64)")
    ax1.set_ylabel("Wall-clock time (ms)")
    ax1.set_title("Cubic Scaling of Dense Matrix Operations")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.2)

    n_grid = np.geomspace(100, 35000, 200)
    mem_mb = (n_grid ** 2 * 8.0) / (1024 ** 2)
    ax2.loglog(n_grid, mem_mb, color="#1f77b4", lw=2.0, label="Dense $N \\times N$ (float64, 8 B/entry)")
    ax2.scatter(ns, [r["memory_mb"] for r in scaling_records], color="#d95f02", zorder=4, label="Benchmarked sizes")
    ax2.scatter([33153], [(33153 ** 2 * 8) / (1024 ** 2)], color="#d62728", s=55, zorder=5, label="Full Newton Hessian ($P=33{,}153$: 8.2 GB)")
    ax2.axhline(8.0, color="gray", ls="--", lw=1.0, label="Typical L3 cache (~8–32 MB)")
    ax2.set_xlabel("Matrix dimension $N$")
    ax2.set_ylabel("Memory footprint (MB)")
    ax2.set_title("Quadratic Memory Scaling $\\mathcal{O}(N^2)$")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.savefig(img_dir / "matrix_scaling_benchmark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main() -> None:
    out_dir = Path(__file__).resolve().parent
    img_dir = out_dir / "img"

    print("=" * 78)
    print("WI4635 Project 2 - Exercise 3: Fourier Features for High-Frequency Fitting")
    print("=" * 78)

    # 1. Verify analytic gradients
    grad_errs = verify_gradients()
    print("Finite-difference gradient check PASSED (max abs error):",
          {k: f"{v:.2e}" for k, v in grad_errs.items()})

    # 2. Construct disjoint train/test grids
    x_train, x_test = make_grids(N_TRAIN, N_TEST)
    X_train_scalar = x_train[:, None]
    X_test_scalar = x_test[:, None]
    print(f"Training grid: N={N_TRAIN}, spacing={x_train[1] - x_train[0]:.6f} (1/{round(1/(x_train[1]-x_train[0]))})")
    print(f"Test grid:     N={N_TEST}, spacing={x_test[1] - x_test[0]:.6f} (1/{round(1/(x_test[1]-x_test[0]))}), overlap=0")

    # 3. Initialize shared parameters (a0, c0, d0) and scalar weights b_scalar0
    # Breakpoints u_j = -c_j / b_j ~ Uniform(-1, 1) with b_j in {-1, +1}
    rng = np.random.default_rng(SEED)
    b_scalar0 = rng.choice([-1.0, 1.0], size=(1, HIDDEN_WIDTH)).astype(DTYPE)
    breakpoints0 = rng.uniform(-1.0, 1.0, size=(HIDDEN_WIDTH,)).astype(DTYPE)
    c0 = -b_scalar0[0] * breakpoints0
    a0 = rng.standard_normal(HIDDEN_WIDTH).astype(DTYPE)
    d0 = DTYPE(0.0)

    # 4. Draw fixed random Fourier frequencies and Fourier input weights B_ff0
    omegas = rng.uniform(0.0, FREQ_UPPER, size=(NUM_FREQS,)).astype(DTYPE)
    Phi_train = fourier_features(x_train, omegas)
    Phi_test = fourier_features(x_test, omegas)
    B_ff0 = (
        rng.choice([-1.0, 1.0], size=(2 * NUM_FREQS + 1, HIDDEN_WIDTH)).astype(DTYPE)
        / np.sqrt(2 * NUM_FREQS + 1)
    )

    p_scalar = 3 * HIDDEN_WIDTH + 1
    p_ff = (2 * NUM_FREQS + 3) * HIDDEN_WIDTH + 1
    print(f"\nModel widths & parameter counts:")
    print(f"  Scalar input x:         k={HIDDEN_WIDTH}, D=1,   P={p_scalar:,}")
    print(f"  Fourier features phi(x): k={HIDDEN_WIDTH}, D={2*NUM_FREQS+1}, P={p_ff:,} ({p_ff / p_scalar:.1f}x scalar)")
    print(f"  GD settings: lr={LEARNING_RATE}, updates={N_STEPS}, threshold={MSE_THRESHOLD:.0e}")

    # Check nearest sampled frequency to each target nu
    nearest_gaps = {nu: float(np.min(np.abs(omegas - nu))) for nu in TARGET_NUS}
    print("  Nearest sampled |omega_r - nu|:", {nu: f"{gap:.4f}" for nu, gap in nearest_gaps.items()})
    print(f"\nDrawn random frequencies omega_1, ..., omega_{NUM_FREQS} ~ Uniform(0, {FREQ_UPPER:.0f}) (sorted):")
    print(np.array2string(np.sort(omegas), precision=4, max_line_width=92, separator=", "))

    # 5. Exercise 3(a) and 3(b)
    print("\n--- Main Comparison: Exercise 3(a) Scalar vs. Exercise 3(b) Fourier Features ---")
    scalar_results: dict[int, dict] = {}
    ff_results: dict[int, dict] = {}
    for nu in TARGET_NUS:
        y_train = np.sin(nu * np.pi * x_train)
        y_test = np.sin(nu * np.pi * x_test)

        res_s = train_full_batch_gd(X_train_scalar, y_train, X_test_scalar, y_test, a0, b_scalar0, c0, d0)
        res_f = train_full_batch_gd(Phi_train, y_train, Phi_test, y_test, a0, B_ff0, c0, d0)
        scalar_results[nu] = res_s
        ff_results[nu] = res_f

        s_pass = "PASS" if res_s["final_test_mse"] <= MSE_THRESHOLD else "FAIL"
        f_pass = "PASS" if res_f["final_test_mse"] <= MSE_THRESHOLD else "FAIL"
        print(
            f"  nu={nu:2d} | Scalar: train={res_s['final_train_mse']:.3e}, test={res_s['final_test_mse']:.3e} [{s_pass}] "
            f"({res_s['elapsed_sec']:.2f}s) | "
            f"Fourier: train={res_f['final_train_mse']:.3e}, test={res_f['final_test_mse']:.3e} [{f_pass}] "
            f"({res_f['elapsed_sec']:.2f}s)"
        )

    # 6. Control 1: Wide scalar network (k=1024, 8x wider -> 3,073 params)
    print("\n--- Control 1: Wider Scalar Network (k=1024, 3,073 params) ---")
    k_wide = 1024
    rng_c1 = np.random.default_rng(SEED)
    b_w0 = rng_c1.choice([-1.0, 1.0], size=(1, k_wide)).astype(DTYPE)
    u_w0 = rng_c1.uniform(-1.0, 1.0, size=(k_wide,)).astype(DTYPE)
    c_w0 = -b_w0[0] * u_w0
    a_w0 = rng_c1.standard_normal(k_wide).astype(DTYPE)
    d_w0 = DTYPE(0.0)
    wide_results: dict[int, dict] = {}
    for nu in TARGET_NUS:
        y_train = np.sin(nu * np.pi * x_train)
        y_test = np.sin(nu * np.pi * x_test)
        res_w = train_full_batch_gd(X_train_scalar, y_train, X_test_scalar, y_test, a_w0, b_w0, c_w0, d_w0)
        wide_results[nu] = res_w
        w_pass = "PASS" if res_w["final_test_mse"] <= MSE_THRESHOLD else "FAIL"
        print(
            f"  nu={nu:2d} | Wide Scalar: train={res_w['final_train_mse']:.3e}, "
            f"test={res_w['final_test_mse']:.3e} [{w_pass}] ({res_w['elapsed_sec']:.2f}s)"
        )

    # 7. Control 2: Low-band Fourier features (omega ~ Uniform(0, 8), IDENTICAL 33,153 params)
    print("\n--- Control 2: Low-Band Fourier Features omega~U(0,8) (k=128, m=128, 33,153 params) ---")
    rng_c2 = np.random.default_rng(SEED + 100)
    omegas_low = rng_c2.uniform(0.0, 8.0, size=(NUM_FREQS,)).astype(DTYPE)
    Phi_train_low = fourier_features(x_train, omegas_low)
    Phi_test_low = fourier_features(x_test, omegas_low)
    lowband_results: dict[int, dict] = {}
    for nu in TARGET_NUS:
        y_train = np.sin(nu * np.pi * x_train)
        y_test = np.sin(nu * np.pi * x_test)
        res_l = train_full_batch_gd(Phi_train_low, y_train, Phi_test_low, y_test, a0, B_ff0, c0, d0)
        lowband_results[nu] = res_l
        l_pass = "PASS" if res_l["final_test_mse"] <= MSE_THRESHOLD else "FAIL"
        print(
            f"  nu={nu:2d} | Low-Band FF: train={res_l['final_train_mse']:.3e}, "
            f"test={res_l['final_test_mse']:.3e} [{l_pass}] ({res_l['elapsed_sec']:.2f}s)"
        )

    # 8. Initial empirical NTK eigenvalue spectra (513 x 513)
    ntk_scalar = compute_ntk_eigenvalues(X_train_scalar, a0, b_scalar0, c0)
    ntk_ff = compute_ntk_eigenvalues(Phi_train, a0, B_ff0, c0)
    print("\n--- Initial Empirical NTK Eigenvalue Summary ---")
    for label, eig in [("Scalar x", ntk_scalar), ("Fourier phi(x)", ntk_ff)]:
        print(
            f"  {label:14s}: lam_1={eig[0]:.2f}, lam_10={eig[9]:.3e}, "
            f"lam_50={eig[49]:.3e}, lam_128={eig[127]:.3e}, ratio lam_1/lam_128={eig[0]/max(eig[127],1e-16):.2e}"
        )

    # 9. Dense matrix scaling benchmark
    print("\n--- Dense Matrix Scaling Benchmark (float64) ---")
    scaling_records = run_matrix_scaling_benchmark()
    for r in scaling_records:
        print(
            f"  N={r['N']:4d} ({r['entries']:9,d} entries, {r['memory_mb']:6.2f} MB) | "
            f"matmul={r['matmul_ms']:7.2f} ms | chol={r['cholesky_ms']:6.2f} ms | "
            f"solve={r['solve_ms']:6.2f} ms | inv={r['inv_ms']:7.2f} ms"
        )

    # 10. Save plots and JSON summary for reproducibility
    save_plots(
        img_dir,
        x_test,
        omegas,
        scalar_results,
        ff_results,
        wide_results,
        lowband_results,
        ntk_scalar,
        ntk_ff,
        scaling_records,
    )

    summary = {
        "config": {
            "seed": SEED,
            "n_train": N_TRAIN,
            "n_test": N_TEST,
            "hidden_width_k": HIDDEN_WIDTH,
            "num_freqs_m": NUM_FREQS,
            "freq_distribution": f"Uniform(0, {FREQ_UPPER})",
            "learning_rate": LEARNING_RATE,
            "n_steps": N_STEPS,
            "mse_threshold": MSE_THRESHOLD,
            "params_scalar": p_scalar,
            "params_fourier": p_ff,
        },
        "grad_check_max_abs_error": grad_errs,
        "omegas_sorted": np.sort(omegas).tolist(),
        "omegas_raw": omegas.tolist(),
        "nearest_omega_gaps": nearest_gaps,
        "results": {
            str(nu): {
                "scalar_train_mse": scalar_results[nu]["final_train_mse"],
                "scalar_test_mse": scalar_results[nu]["final_test_mse"],
                "scalar_max_loss_inc": scalar_results[nu]["max_loss_increase"],
                "scalar_first_step_below": scalar_results[nu]["first_step_below_threshold"],
                "scalar_time_sec": scalar_results[nu]["elapsed_sec"],
                "ff_train_mse": ff_results[nu]["final_train_mse"],
                "ff_test_mse": ff_results[nu]["final_test_mse"],
                "ff_max_loss_inc": ff_results[nu]["max_loss_increase"],
                "ff_first_step_below": ff_results[nu]["first_step_below_threshold"],
                "ff_time_sec": ff_results[nu]["elapsed_sec"],
                "wide_scalar_test_mse": wide_results[nu]["final_test_mse"],
                "lowband_ff_test_mse": lowband_results[nu]["final_test_mse"],
            }
            for nu in TARGET_NUS
        },
        "ntk_summary": {
            "scalar": {
                "lam_1": float(ntk_scalar[0]),
                "lam_10": float(ntk_scalar[9]),
                "lam_50": float(ntk_scalar[49]),
                "lam_128": float(ntk_scalar[127]),
                "lam_256": float(ntk_scalar[255]),
            },
            "fourier": {
                "lam_1": float(ntk_ff[0]),
                "lam_10": float(ntk_ff[9]),
                "lam_50": float(ntk_ff[49]),
                "lam_128": float(ntk_ff[127]),
                "lam_256": float(ntk_ff[255]),
            },
        },
        "matrix_scaling": scaling_records,
    }
    (out_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved plots to: {img_dir}")
    print(f"Saved numerical summary to: {out_dir / 'results_summary.json'}")


if __name__ == "__main__":
    main()
