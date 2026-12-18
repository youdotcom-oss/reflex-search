fn main() {
    println!("cargo:rustc-check-cfg=cfg(kleidiai_bf16)");
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "kleidiai")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && std::env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
    {
        println!("cargo:rerun-if-changed=vendor/kleidiai");
        cc::Build::new()
            .include("vendor/kleidiai")
            .file("vendor/kleidiai/kai_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla.c")
            .flag("-march=armv8.2-a+bf16")
            .flag("-fvisibility=hidden")
            .compile("reflex_kleidiai_bf16");
        println!("cargo:rustc-cfg=kleidiai_bf16");
    }
}
