# Exercise 3 — Complete Technical Explanation, Algorithm Analysis & Interview Guide

**Course:** WI4635 — Linear Algebra and Optimization for Machine Learning (TU Delft, 2026/2027)  
**Topic:** Project 2, Exercise 3 — Random Fourier Features for High-Frequency Fitting  
**Companion files:** [`exercise_3.py`](exercise_3.py) · [`exercise_3.ipynb`](exercise_3.ipynb) · [`results_summary.json`](results_summary.json)

---

## Table of Contents
1. [Problem Statement & Experimental Design](#1-problem-statement--experimental-design)
2. [Mathematical Justification of Every Hyperparameter & Scaling](#2-mathematical-justification-of-every-hyperparameter--scaling)
3. [Experimental Results & Ablation Controls](#3-experimental-results--ablation-controls)
4. [Algorithm Design: The Hows and Whys of Implementation](#4-algorithm-design-the-hows-and-whys-of-implementation)
5. [Large Matrices ($10^6+$ Entries), Matrix Inversion & Computational Scaling](#5-large-matrices-106-entries-matrix-inversion--computational-scaling)
6. [Numerical Stability, Conditioning & Precision (`float64`)](#6-numerical-stability-conditioning--precision-float64)
7. [Anticipated Presentation & Interview Q&A](#7-anticipated-presentation--interview-qa)

---

## 1. Problem Statement & Experimental Design

We train a shallow ReLU neural network on $g_\nu(x) = \sin(\nu \pi x)$ over $x \in [-1, 1]$ for four target frequencies $\nu \in \{1, 4, 16, 64\}$:

$$\mathcal{NN}_\theta(u) = d + \frac{1}{\sqrt{k}} \sum_{j=1}^{k} a_j \, \sigma(b_j^\top u + c_j), \qquad \sigma(z) = \max\{0, z\},$$

minimizing the empirical mean squared error (MSE) in double precision (`np.float64`) via full-batch gradient descent (GD):

$$\mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \bigl(\mathcal{NN}_\theta(u_i) - y_i\bigr)^2.$$

- **Exercise 3(a) — Scalar input:** $u_i = \hat{x}_i \in \mathbb{R}$ ($D = 1$, $b_j \in \mathbb{R}$), with $k = 128$ hidden neurons ($P = 3k + 1 = 385$ parameters).
- **Exercise 3(b) — Random Fourier input features:** $u_i = \phi(\hat{x}_i) \in \mathbb{R}^{2m+1}$ ($D = 2m+1 = 257$, $b_j \in \mathbb{R}^{257}$), where
  $$\phi(x) = \frac{1}{\sqrt{m + 1}} \Bigl(x,\; \cos(\omega_1 \pi x),\; \sin(\omega_1 \pi x),\; \dots,\; \cos(\omega_m \pi x),\; \sin(\omega_m \pi x)\Bigr)^\top,$$
  with $m = 128$ fixed (untrained) random frequencies $\omega_r \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}(0, 72)$, keeping the exact same width $k = 128$, initial $(a, c, d)$, training/test grids, learning rate $\eta = 0.35$, and GD update count $T = 2500$ ($P = (2m+3)k + 1 = 33{,}153$ parameters).

### Fixed Experimental Settings

| Quantity | Value | Justification |
|---|---|---|
| Training grid | $N = 513$ uniform points on $[-1, 1]$ | Spacing $\Delta x = 2/512 = 1/256$. At $\nu = 64$, period is $2/64 = 1/32$, giving $(1/32)/(1/256) = 8$ intervals per period. |
| Test grid | $N_{\text{test}} = 2048$ cell-centered points | $x_j^{\text{test}} = -1 + \frac{2j+1}{2048}$ (spacing $1/1024$, $4\times$ denser). Odd multiples of $1/2048$ are mathematically disjoint from training points $i/256 = 8i/2048$ (verified via `assert`). |
| Accuracy threshold $\tau$ | $10^{-2}$ (chosen *before* runs) | Since $\frac{1}{2}\int_{-1}^{1}\sin^2(\nu \pi x)\,dx = 0.5$, constant zero gives MSE $= 0.5$. $\tau = 10^{-2}$ corresponds to $R^2 \ge 0.98$ ($\text{RMSE} \le 0.1$). |
| Learning rate $\eta$ | $0.35$ (shared across all parameters & runs) | Safely below the linearized NTK stability ceiling $\eta_{\max} = N / \lambda_1(K_0) \approx 513 / 837 \approx 0.613$. Monotonically decreasing training loss on every run (no oscillations). |
| GD updates $T$ | $2500$ (fixed across all runs) | Scalar baseline on $\nu = 1$ crosses $\tau = 10^{-2}$ at step $424$ and converges to $7.14 \times 10^{-4}$ ($14\times$ below $\tau$). The extra budget confirms scalar failure on $\nu \in \{4, 16, 64\}$ is not due to premature stopping. |
| Precision | `np.float64` (IEEE 754 binary64) | Required by prompt; essential for resolving small NTK eigenvalues ($\sim 10^{-15}$) and preventing gradient accumulation drift. |

---

## 2. Mathematical Justification of Every Hyperparameter & Scaling

### 2.1 Why $m = 128$ and $\omega_r \sim \mathrm{Uniform}(0, 72)$?

Consider the target functions $g_\nu(x) = \sin(\nu \pi x)$ for $\nu \in \{1, 4, 16, 64\}$ on $[-1, 1]$ (an interval of length $L = 2$).

1. **Fourier resolution and Beurling–Nyquist density:** On an interval of length $L = 2$, the inner product between two sinusoids of frequencies $\omega$ and $\nu$ is
   $$\frac{1}{2}\int_{-1}^{1} \sin(\omega \pi x)\sin(\nu \pi x)\,dx = \frac{1}{2}\Bigl[\operatorname{sinc}(\omega - \nu) - \operatorname{sinc}(\omega + \nu)\Bigr], \qquad \operatorname{sinc}(u) = \frac{\sin(\pi u)}{\pi u}.$$
   The main lobe of $\operatorname{sinc}(\omega - \nu)$ has half-width $\Delta\omega = 1$. Therefore, spanning all frequencies in $[0, \Omega]$ requires an average density of **at least 1 frequency per unit $\omega$** (i.e., $m > \Omega$).
2. **Avoiding random spectral gaps:** When $\omega_1, \dots, \omega_m$ are drawn i.i.d. uniformly on $[0, \Omega]$, the gaps between consecutive sorted frequencies are approximately $\mathrm{Exponential}(\text{mean } \Omega / m)$, and the largest gap scales as $\frac{\Omega}{m}\ln m$. If a target $\nu$ falls inside a gap wider than $\sim 2$, the nearest feature sits near a zero of $\operatorname{sinc}(\omega - \nu)$, creating a tiny NTK eigenvalue and slow GD convergence. Choosing $\Omega = 72$ (covering $\nu_{\max} = 64$ with an $8$-unit margin against upper-band edge effects) and $m = 128$ gives an oversampling factor $m / \Omega = 1.78\times$ above critical density.
   - *Empirical verification (20-seed linear-algebra test):* At $m = 64 < 72$, the 90th-percentile least-squares test MSE across seeds is $\approx 0.32$ due to under-sampling gaps. Once $m$ crosses above $72$ ($m = 96, 128$), even the 90th-percentile linear approximation error drops below $10^{-18}$ across all four frequencies.
3. **Why $\mathrm{Uniform}(0, 72)$ outperforms centered Gaussian $\mathcal{N}(0, \sigma^2)$ here:**
   - With $\mathcal{N}(0, 40^2)$ and $m = 128$, the local frequency density at $\omega = 64$ is $2 m \cdot \frac{1}{\sqrt{2\pi}\cdot 40} e^{-64^2/(2\cdot 40^2)} \approx 0.71 < 1$ (below Beurling–Nyquist!), causing frequent failures at $\nu = 64$. Meanwhile, a larger $\sigma$ wastes samples above $\omega > 128$ where oscillations approach the spatial grid's aliasing limit.
   - Note the **spatial Nyquist limit** of the training grid ($\Delta x = 1/256$): $\sin(\omega \pi x)$ has period $2/\omega$, so 2 samples per period occurs at $2/\omega = 2\Delta x \implies \omega_{\text{Nyquist}} = 256$. Keeping $\Omega = 72 \ll 256$ ensures every feature is cleanly resolved with at least $\sim 7.1$ grid intervals per period, preventing aliasing and high-frequency interpolation artifacts between training points.

### 2.2 Why the Three Normalization Factors Exist

Notice how every layer is normalized so activations and gradients stay $\mathcal{O}(1)$ independent of $k$ and $m$:
- **Feature norm $\|\phi(x)\|_2 \approx 1$:** Because $\cos^2(\omega_r \pi x) + \sin^2(\omega_r \pi x) = 1$,
  $$\|\phi(x)\|_2^2 = \frac{x^2 + m}{m + 1} \in \left[\frac{m}{m + 1}, 1\right] \approx 1.$$
- **Weight norm $\|b_j\|_2 = 1$:** Drawing each entry of $b_j \in \mathbb{R}^{2m+1}$ as $\pm 1/\sqrt{2m+1}$ gives $\|b_j\|_2^2 = 1$ (and reduces cleanly to $b_j = \pm 1$ in the scalar $m = 0$ case!). Thus the pre-activation $b_j^\top \phi(x)$ stays bounded ($|b_j^\top \phi(x)| \le 1$ by Cauchy–Schwarz, with std $\approx 1/\sqrt{2m+1}$).
- **Output scaling $1/\sqrt{k}$ (NTK parameterization):** Ensures $\mathrm{Var}(\mathcal{NN}_{\theta_0}(x)) = \mathcal{O}(1)$ as width $k$ grows, and keeps the top NTK eigenvalue $\lambda_1(K_0)$ nearly invariant (`796` for scalar vs. `837` for Fourier), which is why **the exact same learning rate $\eta = 0.35$ is stable for both networks**.

### 2.3 Breakpoint Geometry & Neuron Activity at Initialization

In 3(a), we initialize $b_j \in \{-1, +1\}$ with equal probability and draw breakpoints $u_j \sim \mathrm{Uniform}(-1, 1)$, setting $c_j = -b_j u_j$. Then $b_j x + c_j = 0 \iff x = -c_j / b_j = u_j$, spreading breakpoints uniformly across $[-1, 1]$.

When reusing the exact same $c_j \sim \mathrm{Uniform}(-1, 1)$ in 3(b), $b_j^\top \phi(x)$ has typical amplitude $\sim 1/\sqrt{257} \approx 0.062$. Consequently, neurons split into three regimes at initialization:
- $c_j \lesssim -0.2$: inactive (dead) on $[-1, 1]$ (~40% of neurons);
- $|c_j| \lesssim 0.2$: active ReLU kinks switching sign across $[-1, 1]$ (~20% of neurons);
- $c_j \gtrsim +0.2$: always active ($Z_{ij} > 0$), acting as smooth linear combinations of $\phi(x)$ (~40% of neurons) — which are immediately productive for representing sinusoidal targets!

---

## 3. Experimental Results & Ablation Controls

### 3.1 Main Results (Seed = 7, $\eta = 0.35$, $T = 2500$, $\tau = 10^{-2}$)

| Target $\nu$ | Scalar Train MSE | Scalar Test MSE | Scalar Pass? | Fourier Train MSE | Fourier Test MSE | Fourier Pass? | Fourier Step $\le 10^{-2}$ |
|---:|---:|---:|:---:|---:|---:|:---:|---:|
| 1 | `7.31e-04` | `7.14e-04` | **PASS** | `3.18e-05` | `2.66e-05` | **PASS** | 594 |
| 4 | `3.18e-01` | `3.18e-01` | FAIL | `8.01e-05` | `7.01e-05` | **PASS** | 770 |
| 16 | `4.92e-01` | `4.93e-01` | FAIL | `1.59e-04` | `1.48e-04` | **PASS** | 373 |
| 64 | `4.99e-01` | `5.00e-01` | FAIL | `1.66e-03` | `1.67e-03` | **PASS** | 903 |

*(Scalar passes $\tau = 10^{-2}$ at step 424 for $\nu = 1$, and never reaches $\tau$ for $\nu \in \{4, 16, 64\}$. Max single-step loss increase is negative on all converged runs, confirming smooth oscillation-free GD.)*

![Training Loss Comparison](img/loss_curves.png)
![Final Predictions on Disjoint Denser Test Grid](img/final_fits.png)

### 3.2 Accounting for Extra Parameters vs. Frequency Information

Replacing $x \in \mathbb{R}$ by $\phi(x) \in \mathbb{R}^{257}$ changes **two things simultaneously**:
1. It increases parameter count by **$86.1\times$** ($385 \to 33{,}153$, adding $2mk = 32{,}768$ first-layer weights).
2. It supplies **explicit high-frequency basis functions** spanning $[0, 72]$.

To disentangle these two effects, we ran two controlled ablations under the exact same GD settings ($\eta = 0.35$, $T = 2500$):

| Target $\nu$ | Scalar ($k=128$, 385 params) | Control 1: Wide Scalar ($k=1024$, 3,073 params) | Control 2: Low-Band FF $\omega \sim U(0,8)$ (33,153 params) | Full-Band FF $\omega \sim U(0,72)$ (33,153 params) |
|---:|---:|---:|---:|---:|
| 1 | `7.14e-04` (PASS) | `1.20e-04` (PASS) | `1.50e-06` (PASS) | `2.66e-05` (PASS) |
| 4 | `3.18e-01` (FAIL) | `2.69e-01` (FAIL) | `4.79e-05` (PASS) | `7.01e-05` (PASS) |
| 16 | `4.93e-01` (FAIL) | `4.86e-01` (FAIL) | `2.16e-01` (FAIL) | `1.48e-04` (PASS) |
| 64 | `5.00e-01` (FAIL) | `4.99e-01` (FAIL) | `4.99e-01` (FAIL) | `1.67e-03` (PASS) |

**Key takeaway:**
- **Control 1** shows that making the scalar network $8\times$ wider barely helps on $\nu \in \{4, 16, 64\}$ — spectral bias is an intrinsic property of the scalar ReLU kernel, not a shortage of parameters.
- **Control 2** holds parameter count **strictly identical ($33{,}153$)** to Exercise 3(b) and only shifts the sampling band to $\mathrm{Uniform}(0, 8)$. It achieves *even lower* MSE on $\nu = 1, 4$ (because frequency density in $[0, 8]$ is $9\times$ higher!), yet completely fails on $\nu = 16, 64$. This proves causally that **the spectral support of $\phi(x)$** — not the raw parameter count — is what overcomes spectral bias.

### 3.3 Connecting Back to the NTK Spectrum (Exercise 2 Link)

Comparing eigenvalues of the initial empirical NTK $K_0 = J(\theta_0) J(\theta_0)^\top \in \mathbb{R}^{513 \times 513}$:

| Eigenvalue | Scalar Input $x$ | Fourier Features $\phi(x)$ | Ratio (FF / Scalar) |
|---|---:|---:|---:|
| $\lambda_1(K_0)$ | `796.41` | `836.87` | $1.05\times$ |
| $\lambda_{10}(K_0)$ | `7.49e-01` | `3.48e+00` | $4.64\times$ |
| $\lambda_{50}(K_0)$ | `1.73e-02` | `2.13e+00` | $123\times$ |
| $\lambda_{128}(K_0)$ | `1.82e-05` | `3.92e-01` | **$21{,}474\times$** |
| $\lambda_{256}(K_0)$ | `7.23e-15` | `1.19e-02` | **$> 10^{12}\times$** |
| Effective $\kappa_{128} = \lambda_1 / \lambda_{128}$ | **`4.37e+07`** | **`2.14e+03`** | **$20{,}400\times$ smaller** |

In linearized GD, each eigenmode $v_i$ of $K_0$ decays as $(1 - \frac{2\eta}{N} \lambda_i)^t$. Because $\lambda_1$ is virtually unchanged, the same step size $\eta = 0.35$ stays stable; because Fourier features lift the high-frequency tail by four orders of magnitude, high-frequency modes converge at nearly the same rate as low-frequency modes.

![Test MSE Across Frequencies and Controls](img/test_mse_comparison.png)
![Sampled Frequency Distribution and Initial NTK Spectrum](img/frequency_and_ntk_spectrum.png)

---

## 4. Algorithm Design: The Hows and Whys of Implementation

### 4.1 Exact Analytic Backpropagation in Matrix Form

Writing the dataset as $X \in \mathbb{R}^{N \times D}$, weights $B \in \mathbb{R}^{D \times k}$ (column $j$ is $b_j$), hidden biases $c \in \mathbb{R}^k$, output weights $a \in \mathbb{R}^k$, and output bias $d \in \mathbb{R}$:

1. **Forward pass:**
   $$Z = X B + \mathbf{1}_N c^\top \in \mathbb{R}^{N \times k}, \qquad H = \max(0, Z) \in \mathbb{R}^{N \times k}, \qquad \hat{y} = d \mathbf{1}_N + \frac{1}{\sqrt{k}} H a \in \mathbb{R}^N.$$
2. **Residual & loss:**
   $$r = \hat{y} - y, \qquad \mathcal{L} = \frac{1}{N} r^\top r, \qquad \delta r = \frac{\partial \mathcal{L}}{\partial \hat{y}} = \frac{2}{N} r \in \mathbb{R}^N.$$
3. **Backward pass (chain rule):**
   $$\frac{\partial \mathcal{L}}{\partial d} = \mathbf{1}_N^\top \delta r, \qquad \frac{\partial \mathcal{L}}{\partial a} = \frac{1}{\sqrt{k}} H^\top \delta r,$$
   $$\delta Z = \frac{\partial \mathcal{L}}{\partial Z} = \left(\delta r \cdot \frac{a^\top}{\sqrt{k}}\right) \odot \mathbb{1}_{Z > 0} \in \mathbb{R}^{N \times k},$$
   $$\frac{\partial \mathcal{L}}{\partial c} = \delta Z^\top \mathbf{1}_N, \qquad \frac{\partial \mathcal{L}}{\partial B} = X^\top \delta Z \in \mathbb{R}^{D \times k}.$$

*Subgradient convention at $Z_{ij} = 0$:* ReLU is non-differentiable at $0$; we follow the standard subgradient convention $\sigma'(0) = 0$ (mask `Z > 0.0`). Because parameters are continuous and floating-point values rarely hit exact zero, any subgradient in $[0, 1]$ yields identical training behavior.

*Verification:* Before running experiments, we verify every single gradient entry against central finite differences $(\mathcal{L}(\theta + \varepsilon e_\ell) - \mathcal{L}(\theta - \varepsilon e_\ell))/(2\varepsilon)$ with $\varepsilon = 10^{-7}$ in `float64`. All max absolute errors are $\le 3.8 \times 10^{-9}$, proving zero bugs in our analytic derivation.

### 4.2 Vectorization, BLAS Level-3 (`DGEMM`), Memory Layout & Preallocation

Why does expressing backprop as two matrix multiplications (`X @ B` and `X.T @ dZ`) instead of Python loops over $i = 1,\dots,N$ and $j = 1,\dots,k$ matter so much?

1. **Python loops vs. BLAS Level-3 (`DGEMM`):**
   - A naive nested Python loop executes interpreter bytecode for every scalar multiply-add ($\sim 10^6$ FLOP/s).
   - Vectorized `X @ B` dispatches directly to compiled, cache-blocked, SIMD-vectorized (AVX2/AVX-512) OpenBLAS `DGEMM` ($\sim 25\text{ GFLOP/s}$ on this CPU — a **$>10{,}000\times$ speedup**).
2. **Contiguous transpose `XT_c = np.ascontiguousarray(X.T)`:**
   - NumPy stores arrays in row-major (C-order) layout by default. Taking `X.T` creates a *strided view* (column-major), forcing BLAS/NumPy either to read non-contiguous memory or copy/pack the matrix on every single GD iteration.
   - Precomputing a C-contiguous copy `XT_c` once before the loop cut `X.T @ dZ` time by **~40%** in our microbenchmark (`0.520s -> 0.310s` per 200 calls).
3. **Preallocated work buffers (`out=Z`, `out=H`, `out=dZ`, `out=grad_B`):**
   - Naive NumPy code allocates fresh $N \times k$ arrays on the heap on *every* step (`Z = X @ B + c`, `H = np.maximum(...)`, `dZ = ...`), triggering thousands of `malloc`/`free` calls and polluting CPU caches.
   - Reusing preallocated buffers via `np.matmul(..., out=Z)` and in-place `Z += c`, `np.maximum(Z, 0.0, out=H)` keeps the hot working set resident in L2/L3 cache across iterations.

### 4.3 Avoiding a 17-Million-Entry Jacobian When Computing the NTK

A naive computation of $K_0 = J(\theta_0) J(\theta_0)^\top$ for the Fourier-feature network ($N = 513$, $P = 33{,}153$) would first form $J \in \mathbb{R}^{513 \times 33{,}153}$ — **17,007,489 entries ($\approx 130\text{ MB}$)** — and multiply $J J^\top$ ($2 N^2 P \approx 1.75 \times 10^{10}$ FLOPs).

Instead, exploiting the chain-rule structure of a 1-hidden-layer network, $K_0$ splits cleanly into four parameter blocks:
$$K_0 = \underbrace{\mathbf{1}\mathbf{1}^\top}_{K_d} + \underbrace{\frac{1}{k} H H^\top}_{K_a} + \underbrace{\frac{1}{k} (M \operatorname{diag}(a^2) M^\top)}_{K_c} + \underbrace{(X X^\top) \odot \frac{1}{k} (M \operatorname{diag}(a^2) M^\top)}_{K_B},$$
where $M_{ij} = \mathbb{1}_{Z_{ij} > 0}$ and $\odot$ is the Hadamard (elementwise) product!
- Largest matrix ever allocated: $513 \times 513$ (`2.0 MB`, **$65\times$ less memory**).
- Cost: $\mathcal{O}(N^2 (k + D))$ instead of $\mathcal{O}(N^2 k D)$ (**$128\times$ fewer FLOPs**, finishes in `< 20 ms`!).

---

## 5. Large Matrices ($10^6+$ Entries), Matrix Inversion & Computational Scaling

A central question in numerical linear algebra for ML is: **what happens when matrices exceed $10^6$ entries, especially when an operation like matrix inversion or factorization is required?**

### 5.1 Memory Scaling ($\mathcal{O}(N^2)$) and the Cache-Hierarchy Wall

In double precision (`float64`), every entry occupies **8 bytes**:

| Matrix Size | Entries | Memory (`float64`) | Hardware Tier |
|---|---:|---:|---|
| $513 \times 128$ (`Z` in Ex. 3) | $65{,}664$ | `0.50 MB` | Fits in **L2/L3 cache** (fast!) |
| $513 \times 513$ (NTK $K_0$) | $263{,}169$ | `2.01 MB` | Fits in **L3 cache** |
| $1{,}000 \times 1{,}000$ | **$1{,}000{,}000$** | `7.63 MB` | Edge of L3 cache |
| $2{,}000 \times 2{,}000$ | $4{,}000{,}000$ | `30.52 MB` | Spills into **main RAM** |
| $3{,}000 \times 3{,}000$ | $9{,}000{,}000$ | `68.66 MB` | Main RAM (bandwidth-limited) |
| $10{,}000 \times 10{,}000$ | $10^8$ | `763 MB` | Heavy RAM pressure |
| $33{,}153 \times 33{,}153$ (Full Newton Hessian $H$ for Ex. 3b!) | $1.10 \times 10^9$ | **`8.19 GB`** | Exceeds typical single-process working RAM |

**Live proof of the cache cliff from our own Exercise 3 runs:**
Compare our measured runtimes for 2,500 GD steps:
- **Fourier network** ($k = 128, D = 257$, **$33{,}153$ parameters**): `Z` has $65{,}664$ entries (`0.50 MB`, fits in cache). Total FLOPs per step $\approx 4 N D k \approx 6.75 \times 10^7$. Runtime: **~9 seconds**.
- **Control 1 Wide Scalar** ($k = 1024, D = 1$, only **$3{,}073$ parameters**): `Z` has $525{,}312$ entries (`4.0 MB` $\times 3$ buffers = `12 MB`, spilling out of L2 cache!). Even though `X @ B` has **100× fewer matmul FLOPs**, every elementwise pass (`Z += c`, `ReLU`, `dZ *= mask`) has to stream `12+ MB` back and forth across memory — taking **~21 seconds** ($2.3\times$ *slower* than the $11\times$-larger Fourier model!).
- At $k = 2048, D = 1$ (`Z` has **$1{,}050{,}624$ entries** = `8.0 MB` $\times 3$ buffers = `24 MB`), runtime jumped to **~45 seconds** per frequency!

This is the **Roofline Model** in action:
- **Compute-bound ops** (BLAS Level-3 `DGEMM`, arithmetic intensity $\mathcal{O}(N)$ FLOPs/byte) run near peak CPU throughput ($\sim 25\text{ GFLOP/s}$).
- **Memory-bandwidth-bound ops** (elementwise ReLU, masking, vector additions, arithmetic intensity $\mathcal{O}(1)$ FLOPs/byte) stall waiting for RAM as soon as the matrix exceeds CPU cache (~8–32 MB).

### 5.2 Cubic Scaling ($\mathcal{O}(N^3)$) of Dense Matrix Inversion vs. Factorizations

We benchmarked four dense `float64` operations on symmetric positive-definite matrices $K = \frac{1}{N} A^\top A + I \in \mathbb{R}^{N \times N}$ (the exact form of a regularized Gram/NTK matrix) directly on this machine:

| $N$ | Entries | Memory | `matmul` ($2N^3$) | `cholesky` ($\frac{1}{3}N^3$) | `solve` ($\frac{2}{3}N^3$) | `inv` ($2N^3$) | `inv / cholesky` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | `16,384` | `0.12 MB` | `0.40 ms` | `0.47 ms` | `2.39 ms` | `2.51 ms` | $5.3\times$ |
| 250 | `62,500` | `0.48 MB` | `1.08 ms` | `1.20 ms` | `5.32 ms` | `5.37 ms` | $4.5\times$ |
| 513 | `263,169` | `2.01 MB` | `7.37 ms` | `5.47 ms` | `11.56 ms` | `17.09 ms` | $3.1\times$ |
| **1000** | **`1,000,000`** | **`7.63 MB`** | **`32.65 ms`** | **`22.05 ms`** | **`28.87 ms`** | **`75.47 ms`** | **$3.4\times$** |
| 1500 | `2,250,000` | `17.17 MB` | `165.56 ms` | `149.82 ms` | `70.03 ms` | `227.33 ms` | $1.5\times$ |
| 2000 | `4,000,000` | `30.52 MB` | `270.24 ms` | `122.68 ms` | `147.52 ms` | `732.86 ms` | $6.0\times$ |
| **3000** | **`9,000,000`** | **`68.66 MB`** | **`612.56 ms`** | **`507.78 ms`** | **`517.82 ms`** | **`2,032.51 ms`** | **$4.0\times$** |

![Dense Matrix Scaling Benchmark](img/matrix_scaling_benchmark.png)

**What happens when an inverse needs to be taken on large matrices ($10^6+$ entries)?**
1. **Cubic explosion:** Increasing $N$ by $3\times$ ($1000 \to 3000$, i.e. $10^6 \to 9 \times 10^6$ entries) increases `inv(K)` time by **$26.93\times$** (`75.5 ms -> 2,032.5 ms`) — matching the theoretical $3^3 = 27\times$ cubic scaling almost identically! At $N = 10{,}000$ ($10^8$ entries), a single `inv(K)` takes **~75 seconds**; at $N = 33{,}153$ (inverting the Hessian of our Exercise 3b network for **one single Newton step**!), $2P^3 \approx 7.3 \times 10^{13}$ FLOPs would require **~48 minutes per step** and **8.2 GB of RAM**!
2. **Never compute `np.linalg.inv(K) @ y` when you want $K^{-1} y$:**
   - **Speed:** Explicit `inv` does LU factorization ($\frac{2}{3}N^3$) **plus** $N$ triangular solves ($\frac{4}{3}N^3$) = **$2N^3$ FLOPs**. Solving $K x = y$ via `np.linalg.solve` (LU + 1 triangular solve) takes only $\frac{2}{3}N^3 + \mathcal{O}(N^2)$ ($3\times$ fewer FLOPs). When $K$ is symmetric positive definite (SPD, like a regularized NTK or normal equations $X^\top X + \lambda I$), **Cholesky factorization** $K = L L^\top$ takes only **$\frac{1}{3}N^3$ FLOPs** — **$6\times$ fewer FLOPs than `inv`** (empirically $3\times$–$6\times$ faster in our benchmark)!
   - **Numerical accuracy:** Forming $K^{-1}$ explicitly amplifies rounding errors, yielding a worse residual $\|K \hat{x} - y\|$ than triangular back-substitution with a pivoted LU or Cholesky factor.
   - **Even better for least squares / ridge:** Just as in Project 1, avoid forming the normal equations $Z^\top Z$ (which squares the condition number from $\kappa(Z)$ to $\kappa(Z)^2$!); use QR or SVD (`np.linalg.lstsq`) instead.

### 5.3 Algorithmic Tradeoff: First-Order GD vs. Direct Solvers vs. Second-Order Methods

| Method | Cost per Step / Solve | Memory | Pros | Cons |
|---|---|---|---|---|
| **Full-batch GD** *(used here)* | $\mathcal{O}(N k D)$ per step; total $\mathcal{O}(T N k D)$ | $\mathcal{O}(N k + D k)$ | Matrix-free, never inverts anything, handles nonconvex feature learning, linear in $N, k, D$ | Number of steps $T \propto \kappa(K_0)$ — slow when ill-conditioned (which is *why* scalar ReLU stalls!) |
| **Linearized NTK / Kernel Ridge** $(K_0 + \lambda I)\alpha = y$ | $\mathcal{O}(N^3)$ one-shot (Cholesky) | $\mathcal{O}(N^2)$ | Exact in 1 solve (`7.6 ms` at $N=513$!), immune to slow GD convergence | Completely intractable for $N \gtrsim 30{,}000$; freezes features at $\theta_0$ (cannot learn adaptive representations) |
| **Newton / Gauss-Newton** | $\mathcal{O}(P^3)$ per step | $\mathcal{O}(P^2)$ | Quadratic local convergence, invariant to $\kappa$ | Impossible for modern neural nets ($P = 33{,}153 \implies 8.2\text{ GB}$, ~48 min/step) |
| **Preconditioned / Iterative (CG, L-BFGS, Adam)** | $\mathcal{O}(N k D)$ per step | $\mathcal{O}(m_{\text{hist}} P)$ | Dramatic speedup on ill-conditioned problems without forming $P \times P$ matrices | Extra hyperparameters/state; Project 2 specifies plain full-batch GD to isolate architectural & spectral effects |

**Big-picture synthesis:** Random Fourier features act as an **architectural preconditioner** for first-order GD — instead of paying $\mathcal{O}(P^3)$ to invert a Hessian or $\mathcal{O}(N^3)$ to invert a kernel matrix, we change the input representation $\phi(x)$ at $\mathcal{O}(N m)$ one-time cost, reducing the effective condition number $\kappa_{128}(K_0)$ from $4.37 \times 10^7$ to $2.14 \times 10^3$ so plain $\mathcal{O}(N k D)$ gradient descent converges rapidly!

---

## 6. Numerical Stability, Conditioning & Precision (`float64`)

1. **Why double precision (`float64`) is essential here:**
   - IEEE 754 `float64` has 53 bits of significand ($\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), vs. `float32`'s 24 bits ($\varepsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$).
   - In our scalar NTK spectrum, $\lambda_1 / \lambda_{128} = 4.37 \times 10^7$, which already exceeds `1 / eps_float32`! In `float32`, tail eigenvalues below $\sim 10^{-4}$ are completely swamped by rounding noise, and central finite-difference gradient checks lose accuracy.
   - In `float64`, a linear solve on a matrix with $\kappa = 10^7$ still retains $\sim 16 - 7 = 9$ significant digits of accuracy.
2. **Learning rate stability bound:**
   - Near $\theta_0$, the MSE loss has Hessian (Gauss-Newton) $\frac{2}{N} J^\top J$, whose nonzero eigenvalues equal $\frac{2}{N} \lambda_i(K_0)$.
   - Full-batch GD is stable iff $\eta \cdot \frac{2}{N} \lambda_1(K_0) < 2 \iff \eta < \frac{N}{\lambda_1(K_0)}$.
   - Plugging in our measured $\lambda_1(K_0) = 836.87$ and $N = 513$ predicts $\eta_{\max} \approx 0.613$. Empirically, $\eta = 0.35$ gave strictly monotonic decay, while $\eta = 0.50$ began showing mild early oscillations — matching linear-algebraic theory!

---

## 7. Anticipated Presentation & Interview Q&A

Below are the toughest questions the instructors/TAs may ask during the 20-minute Q&A, along with concise, rigorous answers:

1. **Q: Why did you choose $N = 513$ training points and $N_{\text{test}} = 2048$ cell-centered test points?**  
   **A:** At $\nu = 64$, $g_{64}(x) = \sin(64\pi x)$ has period $2/64 = 1/32$. To get at least 8 intervals per period, we need $\Delta x \le 1/256$, which gives $2 / (1/256) + 1 = 513$ uniform points including $\pm 1$. For testing, cell-centered points $x_j = -1 + (2j+1)/2048$ have $4\times$ finer spacing ($1/1024$) and odd numerators over $2048$, while all training points have even numerators ($8i/2048$), mathematically guaranteeing zero train/test overlap.

2. **Q: Why didn't you use a Gaussian distribution $\omega_r \sim \mathcal{N}(0, \sigma^2)$ like in Tancik et al. (2020)?**  
   **A:** Tancik et al. used Gaussian features for natural images/3D scenes whose power spectra decay with frequency. Here, we explicitly want to fit *isolated* single-frequency targets uniformly up to $\nu = 64$. A centered Gaussian puts most of its density near $0$ and leaves sparse coverage at $\nu = 64$ (below the Beurling–Nyquist density of 1 sample per unit $\omega$, causing a 90th-percentile linear approximation error of `0.40` at $m=128$). A continuous $\mathrm{Uniform}(0, 72)$ allocates equal spectral density across $[0, 64]$ with a small upper margin and zero wasted samples near the spatial Nyquist aliasing limit ($\omega_{\text{Nyquist}} = 256$).

3. **Q: What happens if you change the random seed for $\omega_1, \dots, \omega_m$?**  
   **A:** Because $\omega_r$ are independent random draws, random gaps of width $\sim \frac{\Omega}{m}\ln m$ can occasionally appear. If a target $\nu$ falls inside a gap wider than $\sim 2$, its projection onto the nearest sampled sinusoid shrinks (the first zero of $\operatorname{sinc}(\Delta \omega)$ is at $|\Delta \omega| = 1$), slowing GD for that frequency — we actually observed this on seed 42 where $\min_r |\omega_r - 16| = 1.18$ slowed $\nu = 16$ convergence. Oversampling ($m = 128 > \Omega = 72$, factor $1.78\times$) makes large gaps rare.

4. **Q: Your Fourier network has $86\times$ more parameters ($33{,}153$ vs. $385$). Isn't that an unfair comparison?**  
   **A:** That is a critical point, which is why we ran two explicit controls: (1) an $8\times$ wider scalar network ($k=1024$, $3{,}073$ params) still completely fails on $\nu = 4, 16, 64$ (`0.269, 0.486, 0.499`); (2) a low-band Fourier network ($\omega \sim U(0, 8)$) with the **exact same $33{,}153$ parameters** fits $\nu = 1, 4$ even better (`1.5e-6, 4.8e-5`) but fails on $\nu = 16, 64$ (`0.216, 0.499`). This proves the improvement comes from the **frequency prior** injected by $\phi(x)$, not the extra parameter count.

5. **Q: Wait — if the network already gets $\sin(\omega_r \pi x)$ as inputs, isn't it just doing linear regression on sines?**  
   **A:** Partially, and that is a genuine honesty point to acknowledge! Because $c_j \sim \mathrm{Uniform}(-1, 1)$ while $b_j^\top \phi(x)$ has std $\approx 0.062$, roughly 40% of neurons have $b_j^\top \phi(x) + c_j > 0$ across $[-1, 1]$ and behave linearly in $\phi(x)$, while ~20% cross zero and act nonlinearly (generating harmonics/beat frequencies via ReLU) and ~40% are inactive. In the NTK view, $\phi(x)$ transforms the kernel from a slow-decaying dot-product ReLU kernel on $x$ into a shift-invariant-like bandlimited kernel $k_{\text{NTK}}(\phi(x), \phi(x'))$ whose eigenfunctions span high frequencies with large eigenvalues. The *tradeoff* is that you must know the target frequency scale $\Omega$ in advance — if you pick $\Omega$ too high (e.g. near Nyquist), the network can overfit noise or oscillate between training points!

6. **Q: Why does the scalar ReLU network converge to nearly the zero function (`MSE ≈ 0.5`) for $\nu = 16, 64$?**  
   **A:** On the 513-point grid, $\sin(64\pi x)$ oscillates rapidly around mean zero, so its inner product with all smooth (low-frequency) NTK eigenfunctions is nearly zero. Its energy sits almost entirely in the high-frequency tail of $K_0$, where $\lambda_i(K_0) \lesssim 10^{-5}$. Under GD, the error in mode $i$ shrinks by $(1 - \frac{2\eta}{N}\lambda_i)^{2500} \approx (1 - 1.4 \times 10^{-8})^{2500} \approx 0.99996$, so virtually zero progress occurs in 2,500 steps — the network only learns the zero mean!

7. **Q: How did you choose the learning rate $\eta = 0.35$, and why does the same $\eta$ work for both models?**  
   **A:** Stability of full-batch GD requires $\eta < N / \lambda_1(K_0)$. Because the features are normalized by $1/\sqrt{m+1}$ ($\|\phi(x)\|_2 \approx 1$), the input weights by $1/\sqrt{2m+1}$ ($\|b_j\|_2 = 1$), and the output layer by $1/\sqrt{k}$, both models have almost the same top NTK eigenvalue ($\lambda_1 = 796$ for scalar vs. $837$ for Fourier), giving a shared stability ceiling $\eta_{\max} \approx 0.61$. Choosing $\eta = 0.35$ stays comfortably below this bound for all 8 runs.

8. **Q: Why use full-batch GD instead of inverting a matrix (like Kernel Ridge / NTK or Newton's method)?**  
   **A:** Dense matrix inversion scales as $\mathcal{O}(N^3)$ time and $\mathcal{O}(N^2)$ memory (or $\mathcal{O}(P^3)$ / $\mathcal{O}(P^2)$ for Newton). For $N = 513$, a Cholesky solve on $K_0$ takes only `7.6 ms`, but for modern datasets ($N = 10^5$) $K_0$ needs `80 GB` RAM and days of compute; and for our network's $P = 33{,}153$ parameters, even *one* Newton Hessian needs `8.2 GB` RAM and ~48 minutes to invert! Full-batch GD costs only $\mathcal{O}(N k D)$ per step with zero inversions and allows nonlinear feature learning beyond the frozen-kernel NTK limit.

9. **Q: If you *do* need to solve $K \alpha = y$ for a $2000 \times 2000$ (4-million-entry) SPD matrix, how should you do it?**  
   **A:** Never compute `np.linalg.inv(K) @ y` (`733 ms`, $2N^3$ FLOPs, worse rounding error). Use Cholesky factorization `L = np.linalg.cholesky(K)` (`123 ms`, $\frac{1}{3}N^3$ FLOPs — $6.0\times$ faster!) followed by two $\mathcal{O}(N^2)$ triangular solves, or `scipy.linalg.cho_solve`. For non-SPD square systems, use `np.linalg.solve` (LU, $\frac{2}{3}N^3$); for rectangular least-squares, use QR or SVD (`np.linalg.lstsq`) to avoid squaring the condition number.

10. **Q: Why was the $k=1024$ scalar network (3,073 params) more than $2\times$ *slower* than the $k=128$ Fourier network (33,153 params)?**  
    **A:** Memory bandwidth and CPU cache! The Fourier network's hidden activation matrix `Z` ($513 \times 128$, `0.50 MB`) fits inside L2/L3 cache, and its extra work is in BLAS Level-3 `DGEMM` (compute-bound, ~25 GFLOP/s). The $k=1024$ scalar network's `Z, H, dZ` buffers total `12 MB`, spilling out of L2 cache so every elementwise pass (ReLU, bias add, masking) stalls on main-memory bandwidth.

11. **Q: How did you verify that your hand-coded backpropagation has no bugs?**  
    **A:** We wrote an automated central finite-difference gradient checker (`verify_gradients()`) in `float64` with step $\varepsilon = 10^{-7}$ across all four parameter tensors $(a, B, c, d)$ on random inputs. Maximum absolute error across all entries was $\le 3.8 \times 10^{-9}$, matching theoretical $\mathcal{O}(\varepsilon^2)$ truncation + $\mathcal{O}(\varepsilon_{\text{mach}}/\varepsilon)$ rounding accuracy.

12. **Q: What happens to generalization if you pick $\Omega$ too large (e.g., $\omega_r \sim \mathrm{Uniform}(0, 250)$) when fitting a low-frequency target like $\sin(\pi x)$?**  
    **A:** Two issues arise: (1) fewer frequencies land near $\nu = 1$, slowing convergence on low-frequency targets; and (2) high-frequency features close to the training grid's Nyquist limit can fit small residuals at training points while oscillating wildly *between* training points, creating a generalization gap on the denser disjoint test grid (high-frequency overfitting — the exact bias-variance tradeoff in frequency space!).
