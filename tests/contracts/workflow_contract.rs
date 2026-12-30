use std::{collections::BTreeSet, fs};

fn rust_files(directory: &str) -> BTreeSet<String> {
    fs::read_dir(directory)
        .expect("target directory")
        .map(|entry| entry.expect("target file").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .map(|path| path.to_str().expect("UTF-8 path").to_owned())
        .collect()
}

#[test]
fn every_benchmark_is_declared_without_the_default_test_harness() {
    let manifest: toml::Value =
        toml::from_str(&fs::read_to_string("Cargo.toml").expect("Cargo manifest"))
            .expect("parse Cargo manifest");
    let benches = manifest["bench"].as_array().expect("benchmark targets");
    let declared = benches
        .iter()
        .map(|bench| {
            assert_eq!(bench["harness"].as_bool(), Some(false));
            format!("benches/{}.rs", bench["name"].as_str().expect("name"))
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(declared, rust_files("benches"));
}

#[test]
fn every_fuzz_target_is_declared_outside_test_and_doc_harnesses() {
    let manifest: toml::Value =
        toml::from_str(&fs::read_to_string("fuzz/Cargo.toml").expect("fuzz manifest"))
            .expect("parse fuzz manifest");
    assert_eq!(
        manifest["package"]["metadata"]["cargo-fuzz"].as_bool(),
        Some(true)
    );
    let targets = manifest["bin"].as_array().expect("fuzz targets");
    let declared = targets
        .iter()
        .map(|target| {
            for harness in ["test", "doc", "bench"] {
                assert_eq!(target[harness].as_bool(), Some(false));
            }
            format!("fuzz/{}", target["path"].as_str().expect("path"))
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(declared, rust_files("fuzz/fuzz_targets"));
}
