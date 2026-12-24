fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = "../../proto";
    let files = [
        "../../proto/cluster/v1/cluster.proto",
        "../../proto/worker/v1/worker.proto",
        "../../proto/model/v1/model.proto",
        "../../proto/inference/v1/inference.proto",
    ];
    for path in files {
        println!("cargo:rerun-if-changed={path}");
    }
    let mut config = tonic_prost_build::Config::new();
    config.protoc_executable(protoc_bin_vendored::protoc_bin_path()?);
    config.skip_source_info();
    config.file_descriptor_set_path(
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("v1.bin"),
    );
    tonic_prost_build::configure().compile_with_config(config, &files, &[root])?;
    Ok(())
}
