use std::fmt::Write as _;

pub const HIERARCHICAL_NORMAL: &str =
    "--global-prior-mean 0 --global-prior-sd 5 --between-patient-sd-prior 2 --known-sigma 1 \
    --chains 2 --timeout-seconds 180";

pub const HIERARCHICAL_NORMAL_CSV: &str = "patient_id,observation\n\
    p-1,0.2\np-1,0.4\np-1,0.6\np-1,0.8\n\
    p-2,0.8\np-2,1.0\np-2,1.2\np-2,1.4\n\
    p-3,1.4\np-3,1.6\np-3,1.8\np-3,2.0\n\
    p-4,2.0\np-4,2.2\np-4,2.4\np-4,2.6\n\
    p-5,2.6\np-5,2.8\np-5,3.0\np-5,3.2\n\
    p-6,3.2\np-6,3.4\np-6,3.6\np-6,3.8\n";

pub const STUDENT_T: &str = "--global-prior-mean 2.5 --global-prior-sd 3 --observation-sd-prior 1 \
    --degrees-of-freedom-excess-rate 0.1 --chains 2 --draws 2000 --target-accept 0.99";
pub const STUDENT_T_CSV: &str = "patient_id,observation\n\
    p-1,0\np-1,0.1\np-1,0.2\np-1,8\n\
    p-2,1\np-2,1.1\np-2,1.2\np-2,1.3\n\
    p-3,2\np-3,2.1\np-3,2.2\np-3,2.3\n\
    p-4,3\np-4,3.1\np-4,3.2\np-4,3.3\n\
    p-5,4\np-5,4.1\np-5,4.2\np-5,4.3\n\
    p-6,5\np-6,5.1\np-6,5.2\np-6,5.3\n";

pub const BETA_BINOMIAL: &str =
    "--population-alpha 2 --population-beta 2 --concentration-prior-sd 20 --chains 2";

pub const BETA_BINOMIAL_CSV: &str = "patient_id,successes,trials\n\
    p-1,12,100\n\
    p-2,18,100\n\
    p-3,22,100\n\
    p-4,27,100\n\
    p-5,31,100\n\
    p-6,35,100\n\
    p-7,40,100\n\
    p-8,45,100\n";

pub const BETA_BINOMIAL_GROUP: &str =
    "--reference-group MSS --comparison-group MSI --intercept-prior-mean 0 \
    --intercept-prior-sd 2 --group-effect-prior-sd 1 --concentration-prior-sd 20 --chains 2";

pub const BETA_BINOMIAL_GROUP_CSV: &str = "patient_id,group,successes,trials\n\
    mss-1,MSS,16,100\n\
    mss-2,MSS,18,100\n\
    mss-3,MSS,20,100\n\
    mss-4,MSS,22,100\n\
    mss-5,MSS,24,100\n\
    mss-6,MSS,26,100\n\
    mss-7,MSS,28,100\n\
    mss-8,MSS,30,100\n\
    msi-1,MSI,50,100\n\
    msi-2,MSI,52,100\n\
    msi-3,MSI,54,100\n\
    msi-4,MSI,56,100\n\
    msi-5,MSI,58,100\n\
    msi-6,MSI,60,100\n\
    msi-7,MSI,62,100\n\
    msi-8,MSI,64,100\n";

pub const BETA_BINOMIAL_GROUP_GENDER: &str =
    "--reference-group MSS --comparison-group MSI --reference-gender Male \
    --comparison-gender Female --intercept-prior-mean 0 --intercept-prior-sd 2 \
    --group-effect-prior-sd 1 --gender-effect-prior-sd 1 --concentration-prior-sd 20 \
    --chains 2";

pub const BETA_BINOMIAL_GROUP_GENDER_CSV: &str = "patient_id,group,gender,successes,trials\n\
    mss-m-1,MSS,Male,18,100\n\
    mss-m-2,MSS,Male,20,100\n\
    mss-m-3,MSS,Male,22,100\n\
    mss-m-4,MSS,Male,24,100\n\
    mss-f-1,MSS,Female,28,100\n\
    mss-f-2,MSS,Female,30,100\n\
    mss-f-3,MSS,Female,32,100\n\
    mss-f-4,MSS,Female,34,100\n\
    msi-m-1,MSI,Male,48,100\n\
    msi-m-2,MSI,Male,50,100\n\
    msi-m-3,MSI,Male,52,100\n\
    msi-m-4,MSI,Male,54,100\n\
    msi-f-1,MSI,Female,58,100\n\
    msi-f-2,MSI,Female,60,100\n\
    msi-f-3,MSI,Female,62,100\n\
    msi-f-4,MSI,Female,64,100\n";

pub const BETA_BINOMIAL_SLIDES: &str =
    "--reference-group MSS --comparison-group MSI --reference-gender Male \
    --comparison-gender Female --intercept-prior-mean 0 --intercept-prior-sd 2 \
    --group-effect-prior-sd 1 --gender-effect-prior-sd 1 --patient-log-odds-sd-prior-sd 1 \
    --slide-concentration-prior-sd 20 --chains 2 --target-accept 0.99";
pub fn beta_binomial_slides() -> String {
    let mut csv = String::from("slide_id,patient_id,group,gender,successes,trials\n");
    for (group, gender, baseline) in [
        ("MSS", "Male", 36),
        ("MSS", "Female", 68),
        ("MSI", "Male", 98),
        ("MSI", "Female", 130),
    ] {
        for patient in 0..4 {
            for (slide, offset) in [(0, 0), (1, 4)] {
                writeln!(
                    csv,
                    "{group}-{gender}-{patient}-s{slide},{group}-{gender}-{patient},{group},{gender},{},200",
                    baseline + patient * 3 + offset
                )
                .unwrap();
            }
        }
    }
    csv
}

pub const DIRICHLET_MULTINOMIAL: &str =
    "--reference-group MSS --comparison-group MSI --logit-prior-sd 1.5 \
    --group-effect-prior-sd 1 --concentration-prior-sd 50 --chains 2";

pub fn dirichlet_multinomial() -> String {
    let mut csv = String::from("patient_id,group,class_id,count\n");
    for index in 0..8 {
        for (class_id, count) in [
            ("Neoplastic", 68 + index),
            ("Inflammatory", 22 - index / 2),
            ("Connective", 10 - index / 2),
        ] {
            writeln!(csv, "mss-{index},MSS,{class_id},{count}").unwrap();
        }
    }
    for index in 0..8 {
        for (class_id, count) in [
            ("Neoplastic", 38 - index / 2),
            ("Inflammatory", 42 + index),
            ("Connective", 20 - index / 2),
        ] {
            writeln!(csv, "msi-{index},MSI,{class_id},{count}").unwrap();
        }
    }
    csv
}

pub const HURDLE: &str =
    "--reference-group MSS --comparison-group MSI --presence-intercept-prior-mean 0 \
    --presence-intercept-prior-sd 2 --presence-group-effect-prior-sd 2 \
    --abundance-intercept-prior-mean -2 --abundance-intercept-prior-sd 2 \
    --abundance-group-effect-prior-sd 2 --concentration-prior-sd 50 --chains 4 --tune 600 \
    --draws 600 --target-accept 0.95 --timeout-seconds 180";
pub fn hurdle() -> String {
    let mut csv = String::from("patient_id,group,successes,trials\n");
    for index in 0..12 {
        let successes = if index < 8 { 0 } else { 2 + index % 3 };
        writeln!(csv, "mss-{index},MSS,{successes},100").unwrap();
    }
    for index in 0..12 {
        let successes = if index < 2 { 0 } else { 25 + index % 6 };
        writeln!(csv, "msi-{index},MSI,{successes},100").unwrap();
    }
    csv
}

pub const ORDINAL_GROUP: &str =
    "--reference-group MSS --comparison-group MSI --ordered-levels I,II,III,IV \
    --cutpoint-prior-sd 2 --group-effect-prior-sd 2 --chains 4 --tune 400 --draws 400 \
    --target-accept 0.95 --timeout-seconds 180";

pub fn ordinal_group() -> String {
    let mut csv = String::from("patient_id,group,outcome\n");
    for index in 0..12 {
        let outcome = if index < 9 { "I" } else { "II" };
        writeln!(csv, "mss-{index},MSS,{outcome}").unwrap();
    }
    for index in 0..12 {
        let outcome = if index < 3 { "III" } else { "IV" };
        writeln!(csv, "msi-{index},MSI,{outcome}").unwrap();
    }
    csv
}

pub const ORDINAL_GROUP_SITE: &str = "--reference-group MSS --comparison-group MSI \
    --ordered-levels I,II,III,IV --cutpoint-prior-sd 2 --group-effect-prior-sd 2 \
    --site-intercept-sd-prior-sd 1 --site-group-slope-sd-prior-sd 1 --chains 4 --tune 800 \
    --draws 800 --target-accept 0.95 --timeout-seconds 180";

pub const NONPROPORTIONAL_ORDINAL: &str = "--reference-group MSS --comparison-group MSI \
    --ordered-levels I,II,III,IV --cutpoint-prior-sd 2 --site-intercept-sd-prior-sd 1 --chains 4 \
    --tune 800 --draws 800 --target-accept 0.95 --timeout-seconds 180";
pub fn nonproportional_ordinal_sites() -> String {
    let mut csv = String::from("patient_id,site_id,group,outcome\n");
    for site in 0..8 {
        for (prefix, group, outcomes) in [
            ("a", "MSS", ["I", "I", "I", "I", "II", "III", "IV", "IV"]),
            ("b", "MSI", ["I", "II", "II", "II", "II", "II", "III", "IV"]),
        ] {
            for (index, outcome) in outcomes.into_iter().enumerate() {
                writeln!(csv, "s{site}-{prefix}-{index},s{site},{group},{outcome}").unwrap();
            }
        }
    }
    csv
}
