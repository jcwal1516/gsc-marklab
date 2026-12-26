use std::fmt::Write as _;

pub const PROJECTED_VARIOGRAMS: &str =
    "--components 1 --permutations 20 --seed 731 --timeout-seconds 120";

pub const BINS: &str = "bin_id,lower_um,upper_um\nnear,0,2\nmid,2,4\nfar,4,7\n";

pub fn embeddings() -> String {
    let mut csv = String::from(
        "object_id,biological_unit,split,permutation_stratum,x_um,y_um,embedding_0,embedding_1\n",
    );
    for (unit, split, second) in [
        ("training-unit", "train", [0.0, 0.0, 0.0, 0.0]),
        ("held-out-unit", "test", [0.0, 1000.0, -1000.0, 500.0]),
    ] {
        for index in 0..4 {
            writeln!(
                csv,
                "{unit}-{index},{unit},{split},{unit},{},0,{index},{}",
                [0, 1, 3, 6][index],
                second[index]
            )
            .unwrap();
        }
    }
    csv
}
