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
    let Ok(sdk) = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-path"])
        .output()
    else {
        return;
    };
    if !sdk.status.success() {
        return;
    }
    let Ok(sdk) = String::from_utf8(sdk.stdout) else {
        return;
    };
    let sdk = PathBuf::from(sdk.trim());
    if !sdk.join("usr/include/infiniband/verbs.h").is_file() {
        return;
    }
    cc::Build::new()
        .file("native/thunderbolt.c")
        .flag("-isysroot")
        .flag(sdk.as_os_str().to_str().unwrap())
        .warnings(true)
        .compile("theta_thunderbolt");
    println!("cargo:rustc-cfg=theta_tb_verbs");
}
