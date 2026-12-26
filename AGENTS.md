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

## 纯 Sidra 工程铁律

- **纯 Sidra 铁律**：本仓库业务逻辑一律用纯 Sidra（`.sdr`）编写，只允许最小平台宿主胶水（如系统/Web/Metal/Audio API 桥接）；严禁绕道用 TS/JS/Swift/Python 等写业务逻辑。若 Sidra 语言或标准库对目标平台支持不足，优先补齐 Sidra 自身能力而非在下游绕道。
- **Verify 规范**：可判定不变量优先用 `sidra verify`（`verified def`）覆盖并接入热路径单一事实来源；严禁手写脱离生产迁移函数的独立纸面 `*_protocol.sdr` 模型。
