pub fn nested_field_rows() -> String {
    let mut rows = String::from("patient_id,specimen_id,group,endpoint,value\n");
    for (patient, group, first, second) in [
        ("a1", "A", 2.0, 0.0),
        ("a2", "A", 1.8, 0.2),
        ("b1", "B", 0.0, 2.0),
        ("b2", "B", 0.2, 1.8),
    ] {
        for (slide, offset) in [("s1", -0.05), ("s2", 0.05)] {
            rows.push_str(&format!(
                "{patient},{patient}-{slide},{group},local_mean_abs,{:.17}\n",
                first + offset
            ));
            rows.push_str(&format!(
                "{patient},{patient}-{slide},{group},spde_factor_sd,{:.17}\n",
                second - offset
            ));
        }
    }
    rows
}
