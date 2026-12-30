use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(theta_tb_verbs)");
    println!("cargo:rerun-if-changed=native/thunderbolt.c");
    println!("cargo:rerun-if-env-changed=SDKROOT");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64")
    {
        return;
    }
    let sdk = env::var_os("SDKROOT").map(PathBuf::from).or_else(|| {
        let output = Command::new("xcrun")
            .args(["--sdk", "macosx", "--show-sdk-path"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        Some(PathBuf::from(String::from_utf8(output.stdout).ok()?.trim()))
    });
    let Some(sdk) = sdk else { return };
    if !sdk.join("usr/include/infiniband/verbs.h").is_file() {
        return;
    }
    cc::Build::new()
        .file("native/thunderbolt.c")
        .flag("-isysroot")
        .flag(sdk.as_os_str())
        .warnings(true)
        .compile("theta_thunderbolt");
    println!("cargo:rustc-cfg=theta_tb_verbs");
}
