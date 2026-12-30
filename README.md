# num.sdr

Sidra-idiomatic CPU numerical arrays, BLAS/LAPACK linear algebra, NaN-aware statistics, and `.npy` I/O — **100% pure Sidra with zero custom C code**.

## Why `num.sdr` (and how it differs from NumPy)

`num.sdr` fills the CPU scientific computing layer between `tabular.sdr` (Polars/DuckDB tables), `tensor.sdr` (differentiable deep learning), and `kernel.sdr` (staged GPU/CPU kernel compiler), without importing NumPy's dynamic-typing footguns:

- **Statically-typed elements via Open Concepts**: `NdArray Float` (`f64`), `NdArray Float32` (`f32`), `NdArray Int` (`i32`), `NdArray Int64` (`i64`), and `NdArray Bool` are distinct static types powered by `concept Scalar a` (storage), `concept NpyCodec a` (`.npy` I/O), `concept Real a` (floating-point math), `concept BlasFloat a`, and Sidra's built-in `Add`/`Sub`/`Mul`/`Div`/`Ord` — no stringly-typed `dtype` soup or silent precision loss.
- **Immutable views by default, explicit mutation**: `NdArray a` has pure value semantics — `sliceAxis`, `sliceAxisStep`, `row`, `col`, `diagView`, `transpose2d`, and `reshape` are **O(1) zero-copy views** over Perceus RC-finalized `ForeignPtr` storage. The default `num` facade (`use num.*`) hides internal record constructors and unsafe buffer wrappers so downstream packages cannot forge writable aliases of an immutable `NdArray a`; in-place mutation goes through `MutNdArray a` (`thaw` / `freeze`).
- **Explicit errors & algebraic option ADTs**: Fallible operations return `Result _ NumErr` (`ShapeMismatch`, `RankMismatch`, `InvalidArgument`, `CapacityOverflow`, `SingularMatrix`, `NotPositiveDefinite`, `DTypeMismatch`, …). Options use `Dof` (`Pop` / `Sample`), `Order` (`Asc` / `Desc`), and `TieMethod` (`TieAvg` / `TieMin` / `TieFirst`) instead of magic booleans or kwargs.
- **No silent broadcasting**: `add`/`sub`/`mul`/`div` require exact shape match; 2D row/column broadcasts are explicit (`addRow`, `subRow`, `mulRow`, `divRow`, `addCol`, `subCol`, `mulCol`, `divCol`).
- **Zero-C BLAS/LAPACK**: Direct `extern noalloc` bindings to Apple Accelerate (macOS) and OpenBLAS + LAPACK (Linux) declared via `[[target.native.when]]` in `sidra.toml`. Decompositions return named record ADTs (`Cholesky`, `Eigh`, `Svd`, `Lstsq`).
- **Explicit Zero-Copy Ecosystem Interop (`num.array`)**: `num.array.storageBuf(contiguous(a))` / `num.array.unsafeFromHostBuf(dims, buf, byteLen)` bridge directly to `tensor.tensorFromHostBufOn` and `kernel.rawBufFromExternal` (caller guarantees contiguous layout, `byteOffset == 0`, valid `byteLen`, and no subsequent host mutation).

## Modules

- `num` (`src/num.sdr`) — Ergonomic top-level facade (`use num.*` + `|>`)
- `num.dtype` — `Scalar`, `Real`, `DType`, `NumErr`, `Dof`, `Order`, `TieMethod`, NaN helpers
- `num.array` — `NdArray a`, `MutNdArray a`, constructors, O(1) strided views, scoped pointer & buffer interop (`withContiguousPtr`, `withMutPtr`, SIMD `toFloat32` / `f32ToFloat64`)
- `num.ops` — Elementwise arithmetic, unary/scalar pipelines, explicit row/col broadcasting, masks, IEEE-754 reductions
- `num.linalg` — `BlasFloat` (`matmul`, `matvec`, `gramMatrix`, `syrk`, `syrkUpdate`, `syrkInto`, `blasDot`) + LAPACK (`solve`, `solveSpd`, `solveSpdMany`, `cholesky`, `choleskySolve`, `choleskySolveMany`, `choleskySolveRows`, `eigh`, `svd`, `lstsq`, `olsResid`, `psdFactor`, `ridge`, `det`, `inv`) + zero-alloc raw-pointer BLAS-3/Cholesky kernels (`dsyrkRaw`, `ssyrkRaw`, `dgemmRaw`, `sgemmRaw`, `dpotrfRaw`, `dpotrsRaw`)
- `num.stats` — NaN-aware reductions, `sort`/`argsort`, `quantile`/`median`, `rank`/`pctRank`, `corr`/`rankCorr`, 2D cross-sectional row ops (`demeanRows`, `zscoreRows`, `pctRankRows`), causal 1D rolling & EWM
- `num.npy` — Pure-Sidra `.npy` v1.0/v2.0 & `.npz` reader/writer (`inspectNpy`, `loadNpy`, `saveNpy`, reusable `NpzArchive` with single `mmap`, O(1) CD index, single-pass direct Deflate inflate, and zero-boxing bulk `Ptr` copy/read primitives)
- `num.simd` — Portable `std.simd` (`I8x16`/`F32x4`/`F64x2`) batch `f32 <-> f64` conversion, branchless quantized `Int8 <-> F32/F64` unpack/pack with optional sentinel substitution, and vectorized `F32x4`/`F64x2` buffer kernels

## Quickstart

```sh
sidra check
sidra verify
sidra test
```
