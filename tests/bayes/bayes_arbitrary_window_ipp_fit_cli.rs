#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::{
    bayes_inputs::exact_window::{ipp_events, IPP, IPP_QUADRATURE, IPP_WINDOW},
    command::{command, MARKLAB},
    input_files::InputFiles,
};

#[test]
fn pymc_weighted_exact_window_fit_recovers_positive_covariate_effect() {
    let mut event_csv = String::from("event_id,x_um,y_um,covariate,offset\n");
    for index in 0..10 {
        writeln!(
            event_csv,
            "left-{index:02},{:.6},{:.6},-1,0",
            0.1 + index as f64 * 0.07,
            0.2 + index as f64 * 0.05
        )
        .unwrap();
    }
    for index in 0..40 {
        writeln!(
            event_csv,
            "right-{index:02},{:.6},{:.6},1,0",
            3.05 + (index % 10) as f64 * 0.09,
            0.05 + (index / 10) as f64 * 0.2
        )
        .unwrap();
    }

    let inputs = InputFiles::new(&[
        ("--events", &event_csv),
        ("--quadrature", IPP_QUADRATURE),
        ("--window", IPP_WINDOW),
    ]);
    let result = inputs.run(&format!(
        "bayes fit-arbitrary-window-ipp {IPP} --coefficient-prior-sd 2 --tune 500 --draws 1000 \
         --maximum-quadrature-nodes 4 --maximum-draw-node-work 8000"
    ));
    assert_eq!(
        result["format"],
        "marklab.bayesian_arbitrary_window_ipp_fit"
    );
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(result["backend"]["version"], "6.3.0");
    assert!(result["posterior"]["coefficient"]["mean"].as_f64().unwrap() > 0.5);
    assert!(
        (result["posterior_predictive"]["total_expected_count_mean"]
            .as_f64()
            .unwrap()
            - 50.0)
            .abs()
            < 8.0
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_single_pattern_association"
    );
}

#[cfg(unix)]
#[test]
fn weighted_exact_window_ipp_sensitivity_rejects_events_changed_between_scenarios() {
    use std::{env, ffi::OsString, fs, os::unix::fs::PermissionsExt as _};

    let directory = tempfile::tempdir().expect("tempdir");
    let path = |name: &str| directory.path().join(name);
    let events = ipp_events();
    let (shortened, _) = events.trim_end().rsplit_once('\n').expect("event rows");
    fs::write(path("events"), &events).expect("events");
    fs::write(path("shortened"), format!("{shortened}\n")).expect("shortened events");
    fs::write(path("quadrature"), IPP_QUADRATURE).expect("quadrature");
    fs::write(path("window"), IPP_WINDOW).expect("window");

    let python = env::var_os("MARKLAB_PYTHON").unwrap_or_else(|| {
        OsString::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/target/pymc-venv/bin/python"
        ))
    });
    fs::write(
        path("python"),
        format!(
            "#!/bin/sh\n'{}' \"$@\"\nstatus=$?\n/bin/cp '{}' '{}'\nexit $status\n",
            python.to_str().expect("interpreter path"),
            path("shortened").display(),
            path("events").display(),
        ),
    )
    .expect("interpreter");
    fs::set_permissions(path("python"), fs::Permissions::from_mode(0o755)).expect("executable");

    command(
        MARKLAB,
        &format!(
            "bayes arbitrary-window-ipp-sensitivity {IPP} --coefficient-prior-sd 2 --tune 500 \
             --draws 1000 --maximum-quadrature-nodes 4 --maximum-draw-node-work 8000 \
             --material-standardized-shift 0.75"
        ),
        &[
            ("--events", &path("events")),
            ("--quadrature", &path("quadrature")),
            ("--window", &path("window")),
            ("--out", &path("output")),
        ],
    )
    .env("MARKLAB_PYTHON", path("python"))
    .assert()
    .code(1)
    .stderr(predicates::str::contains(
        "arbitrary-window IPP input changed across sensitivity scenarios",
    ));
    assert!(!path("output").exists());
}
