//! Worker package versions follow `workers/python/uv.lock`. The Python series follows
//! `workers/python/pyproject.toml`. Workers reject mismatches and record their versions.

pub const PYTHON_VERSION: &str = "3.12";
pub const PYMC_VERSION: &str = "6.3.0";
pub const PYTENSOR_VERSION: &str = "3.2.4";
pub const NUMPYRO_VERSION: &str = "0.21.0";
pub const JAX_VERSION: &str = "0.11.1";
pub const NUMPY_VERSION: &str = "2.4.6";
pub const SCIPY_VERSION: &str = "1.18.1";
pub const POT_VERSION: &str = "0.9.7.post1";
pub const GUDHI_VERSION: &str = "3.13.0";
pub const ARVIZ_VERSION: &str = "1.3.0";
pub const ARVIZ_STATS_VERSION: &str = "1.3.1";
pub const TORCH_VERSION: &str = "2.13.0";

pub const SCIPY_BACKEND: &str = "scipy-1.18.1";
pub const NUMPY_SCIPY_BACKEND: &str = "numpy-2.4.6+scipy-1.18.1";
pub const SCIPY_PYTENSOR_BACKEND: &str = "scipy-1.18.1+pytensor-3.2.4";
pub const SCIPY_PYTENSOR_PYMC_BACKEND: &str = "scipy-1.18.1+pytensor-3.2.4+pymc-6.3.0";
pub const ARVIZ_BACKEND: &str = "arviz-1.3.0+arviz-stats-1.3.1";
pub const SBI_BACKEND: &str = "sbi-0.26.1";
pub const GUDHI_BACKEND: &str = "gudhi-3.13.0";
pub const GUDHI_SCIKIT_IMAGE_SCIPY_BACKEND: &str = "gudhi-3.13.0+scikit-image-0.26.0+scipy-1.18.1";

#[cfg(test)]
mod tests {
    use super::*;

    fn locked_version(lock: &str, package: &str) -> Option<String> {
        lock.split("[[package]]")
            .find(|entry| entry.contains(&format!("\nname = \"{package}\"\n")))
            .and_then(|entry| {
                entry
                    .lines()
                    .find_map(|line| line.strip_prefix("version = "))
            })
            .map(|version| version.trim_matches('"').to_owned())
    }

    #[test]
    fn every_pinned_backend_matches_the_worker_lock_file() {
        let lock_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../workers/python/uv.lock");
        let lock = std::fs::read_to_string(lock_path).expect("worker lock file");
        let single = [
            ("pymc", PYMC_VERSION),
            ("pytensor", PYTENSOR_VERSION),
            ("numpyro", NUMPYRO_VERSION),
            ("jax", JAX_VERSION),
            ("numpy", NUMPY_VERSION),
            ("scipy", SCIPY_VERSION),
            ("pot", POT_VERSION),
            ("gudhi", GUDHI_VERSION),
            ("arviz", ARVIZ_VERSION),
            ("arviz-stats", ARVIZ_STATS_VERSION),
            ("torch", TORCH_VERSION),
        ];
        for (package, version) in single {
            assert_eq!(
                locked_version(&lock, package).as_deref(),
                Some(version),
                "{package}"
            );
        }
        for identity in [
            SCIPY_BACKEND,
            NUMPY_SCIPY_BACKEND,
            SCIPY_PYTENSOR_BACKEND,
            SCIPY_PYTENSOR_PYMC_BACKEND,
            ARVIZ_BACKEND,
            SBI_BACKEND,
            GUDHI_BACKEND,
            GUDHI_SCIKIT_IMAGE_SCIPY_BACKEND,
        ] {
            for component in identity.split('+') {
                let (package, version) = component.rsplit_once('-').expect("name-version");
                assert_eq!(
                    locked_version(&lock, package).as_deref(),
                    Some(version),
                    "{identity}"
                );
            }
        }
        let requires_python = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../workers/python/pyproject.toml"
        ))
        .expect("worker project");
        assert!(requires_python.contains(&format!("requires-python = \">={PYTHON_VERSION},")));
    }
}
