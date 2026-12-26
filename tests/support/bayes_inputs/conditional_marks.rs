use std::fmt::Write as _;

pub const ONE_PATTERN: &str = "--reference-type A --radius-um 1.5 --intercept-prior-sd 2 \
    --interaction-prior-sd 1 --tune 750 --draws 1000 --target-accept 0.95 --seed 20260829 \
    --maximum-points 100 --maximum-neighbor-visits 10000 --maximum-edges 1000 \
    --maximum-draw-parameter-work 40000 --maximum-working-bytes 1048576 --timeout-seconds 300";
pub fn segregated_types() -> String {
    let mut csv = String::from("point_id,x_um,y_um,type_id\n");
    for (type_index, type_id) in ["A", "B", "C"].into_iter().enumerate() {
        for point_index in 0..30 {
            let x = type_index as f64 * 100.0 + (point_index % 6) as f64;
            let y = (point_index / 6) as f64;
            writeln!(csv, "{type_id}-{point_index:02},{x},{y},{type_id}").unwrap();
        }
    }
    csv
}

pub const PATIENT_GROUPS: &str = "--reference-group MSS --reference-type A --radius-um 1.5 \
    --intercept-prior-sd 2 --interaction-prior-sd 1 --group-effect-prior-sd 1 \
    --patient-sd-prior-scale 0.5 --pattern-sd-prior-scale 0.5 --chains 2 --seed 20260829 \
    --maximum-patients 10 --maximum-patterns 20 --maximum-points 1000 --maximum-types 4 \
    --maximum-neighbor-visits 100000 --maximum-edges 10000 --maximum-draw-parameter-work 1000000 \
    --maximum-working-bytes 16777216 --timeout-seconds 300";
pub fn segregated_and_mixed_groups() -> String {
    let mut csv = String::from("pattern_id,patient_id,group,point_id,x_um,y_um,type_id\n");
    for group in ["MSS", "MSI"] {
        for patient_index in 0..4 {
            let patient = format!("{group}-p{patient_index}");
            for slide_index in 0..2 {
                let pattern = format!("{patient}-s{slide_index}");
                for point_index in 0..45 {
                    let type_index = point_index % 3;
                    let type_id = ["A", "B", "C"][type_index];
                    let step = (point_index / 3 % 5) as f64;
                    let x = if group == "MSS" {
                        type_index as f64 * 100.0 + step
                    } else {
                        step * 3.0 + type_index as f64
                    };
                    let y = (point_index / 15) as f64;
                    writeln!(
                        csv,
                        "{pattern},{patient},{group},{pattern}-{point_index:03},{x},{y},{type_id}"
                    )
                    .unwrap();
                }
            }
        }
    }
    csv
}
