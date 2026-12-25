# AGENTS.md — Architecture & Maintenance Rules (`num.sdr`)

Sidra-idiomatic CPU numerical arrays, BLAS/LAPACK linear algebra, NaN-aware statistics, and `.npy` I/O.

## Design Boundaries

- **CPU numerical layer only**: No reverse-mode autograd (belongs in `tensor.sdr`), no GPU shader/kernel compilation (belongs in `kernel.sdr`), no SQL/DataFrame relational engine (belongs in `tabular.sdr`).
- **Zero custom C code**: Keep all array kernels, sorting, statistics, and `.npy` parsing in pure Sidra (`ForeignPtr` / `local Ptr` / `std.simd`). Use direct `extern noalloc` bindings + `[[target.native.when]]` in `sidra.toml` for platform BLAS/LAPACK.
- **Sidra Taste**:
  - Zero `Mk*` constructor prefixes; use single-constructor record shorthands (`Cholesky`, `Eigh`, `Svd`, `Lstsq`, `NpyHeader`).
  - No silent broadcasting or silent `NaN` swallowing on singular/non-SPD systems: return `Result _ NumErr`.
  - Keep `NdArray a` strictly immutable; isolate in-place writes to `MutNdArray a`.
  - Always check NaN via `isNan64` / `isNan32` (`!(x == x)`), never `x != x`.

## Verification

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test
```
