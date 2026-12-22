# KleidiAI BF16 kernel

Unmodified subset of [Arm KleidiAI at `88fe033777811c3ca7ab0f6700298be8447574cf`](https://github.com/ARM-software/kleidiai/tree/88fe033777811c3ca7ab0f6700298be8447574cf), licensed under [Apache-2.0](Apache-2.0.txt). Copyright and SPDX notices are retained in each file.

- The `.c` file and matching header come from `kai/ukernels/matmul/matmul_clamp_f32_bf16p_bf16p/`.
- `kai/kai_common.h` retains its upstream path.
- `Apache-2.0.txt` comes from `LICENSES/`.

Only the `kleidiai` feature on little-endian Linux AArch64 compiles this source. The SDK packs the operands and applies the original per-column scales. No build-time downloads are needed for the kernel.
