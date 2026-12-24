use std::{env, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    let status = command
        .status()
        .expect("CMake and a C/C++ toolchain are required");
    assert!(status.success(), "{command:?} failed");
}

fn main() {
    let root = PathBuf::from("../../third_party/ggml");
    assert!(
        root.join("CMakeLists.txt").is_file(),
        "Missing GGML. Run git submodule update --init third_party/ggml"
    );
    for path in ["CMakeLists.txt", "bridge.c", "../../third_party/ggml"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("native");
    let mut configure = Command::new("cmake");
    configure
        .args(["-S", ".", "-B"])
        .arg(&out)
        .arg("-DCMAKE_BUILD_TYPE=Release");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let android = os == "android";
    if android {
        assert_eq!(env::var("CARGO_CFG_TARGET_ARCH").unwrap(), "aarch64");
        println!("cargo:rerun-if-env-changed=NDK");
        let ndk = env::var("NDK").expect("set NDK to the Android NDK root");
        configure
            .arg(format!(
                "-DCMAKE_TOOLCHAIN_FILE={ndk}/build/cmake/android.toolchain.cmake"
            ))
            .args(["-DANDROID_ABI=arm64-v8a", "-DANDROID_PLATFORM=android-24"]);
    } else {
        assert_eq!(
            env::var("HOST"),
            env::var("TARGET"),
            "unsupported cross target"
        );
    }
    run(&mut configure);
    run(Command::new("cmake").arg("--build").arg(&out).args([
        "--config",
        "Release",
        "--target",
        "theta_ggml",
        "--parallel",
        "3",
    ]));
    println!(
        "cargo:rustc-link-search=native={}",
        out.join("lib").display()
    );
    for lib in ["theta_ggml", "ggml-cpu", "ggml-base"] {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    if android {
        println!("cargo:rustc-link-lib=static:-bundle=c++_static");
        println!("cargo:rustc-link-lib=static:-bundle=c++abi");
        println!("cargo:rustc-link-lib=log");
    } else if os == "macos" {
        println!("cargo:rustc-link-lib=c++");
    } else if os == "windows" {
        println!("cargo:rustc-link-lib=advapi32");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
