use std::fmt::Write as _;
pub const DESIGN: &str = "--reference-group reference --comparison-group comparison \
    --jitter 0.000001 --maximum-patients 8 --maximum-patterns 16 --maximum-nodes-per-pattern 4 \
    --maximum-total-nodes 64";
pub const PRIORS: &str = "--intercept-prior-mean 1 --intercept-prior-sd 1 \
    --group-effect-prior-sd 1 --covariate-effect-prior-sd 1 --patient-sd-prior-scale 0.5 \
    --pattern-sd-prior-scale 0.5";

pub const TYPES: &str = "--reference-type A --maximum-types 3";
pub const CORRELATED_TYPES: &str = "--reference-group reference --comparison-group comparison \
    --reference-type A --intercept-prior-mean 2 --intercept-prior-sd 1 \
    --group-effect-prior-sd 0.3 --covariate-effect-prior-sd 0.2 --patient-sd-prior-scale 0.15 \
    --pattern-sd-prior-scale 0.15 --field-amplitude-prior-scale 1.5 \
    --field-length-scale-prior-scale-um 1.5 --lkj-concentration 2 --jitter 0.000001 --chains 2 \
    --tune 100 --draws 100 --target-accept 0.9 --seed 20260831 --maximum-patients 8 \
    --maximum-patterns 16 --maximum-types 3 --maximum-nodes-per-pattern 9 \
    --maximum-total-nodes 144 --maximum-total-node-type-rows 432 --maximum-total-events 5000 \
    --maximum-draw-node-type-work 86400 --maximum-kernel-cube-work 11664 \
    --maximum-coregionalization-work 500000 --maximum-tree-depth 10 --timeout-seconds 600";
pub const TYPES_SBC: &str = "--intercept-prior-mean 0.5 --intercept-prior-sd 0.4 \
    --group-effect-prior-sd 0.3 --covariate-effect-prior-sd 0.2 --patient-sd-prior-scale 0.15 \
    --pattern-sd-prior-scale 0.15 --field-amplitude-prior-scale 0.15 \
    --field-length-scale-prior-scale-um 1 --replicates-per-scenario 1 --chains 2 --tune 100 \
    --draws 100 --target-accept 0.9 --seed 20260831 --maximum-total-node-type-rows 192 \
    --maximum-total-events 5000 --maximum-draw-node-type-work 38400 \
    --maximum-kernel-cube-work 1024 --maximum-tree-depth 10 \
    --maximum-simulated-node-type-work 960 --maximum-total-iterations 2000 \
    --maximum-ppc-pair-work 4096000 --maximum-working-bytes 536870912 --timeout-seconds 600";

struct Node {
    group: usize,
    patient: usize,
    pattern: usize,
    index: usize,
}

impl Node {
    fn cell(&self, side: usize) -> (usize, usize) {
        (self.index % side, self.index / side)
    }
}
pub fn separated_groups() -> String {
    single_type(|node| [3, 12][node.group] + node.cell(2).0 + node.pattern + node.patient * 2)
}

pub fn constant_counts() -> String {
    single_type(|_| 2)
}

fn single_type(count: impl Fn(&Node) -> usize) -> String {
    table("", 4, |node| {
        let (ix, iy) = node.cell(2);
        let covariate = ix as i32 * 2 - 1;
        vec![format!(
            "{},{},1,4,{covariate},{}",
            ix as f64 + 0.5,
            iy as f64 + 0.5,
            count(node)
        )]
    })
}
pub fn type_specific_group_shift() -> String {
    multitype(|node, type_index| {
        let base = [[3, 6, 4], [12, 6, 4]][node.group][type_index];
        base + node.cell(2).0 + node.pattern + node.patient % 2
    })
}

pub fn rising_types() -> String {
    multitype(|node, type_index| 2 + type_index + node.cell(2).0)
}

fn multitype(count: impl Fn(&Node, usize) -> usize) -> String {
    typed_table(4, |node, type_index| {
        let (ix, iy) = node.cell(2);
        let covariate = ix as i32 * 2 - 1;
        format!(
            "{},{},1,4,{covariate},{}",
            ix as f64 + 0.5,
            iy as f64 + 0.5,
            count(node, type_index)
        )
    })
}
pub fn one_event_per_type(first_covariate: i32) -> String {
    typed_table(4, |node, _| {
        let covariate = node.index as i32 * 2 + first_covariate;
        format!("{},0,1,4,{covariate},1", node.index as f64 + 0.5)
    })
}
pub fn correlated_types() -> String {
    typed_table(9, |node, type_index| {
        let (ix, iy) = node.cell(3);
        let counts = if ix == iy { [20, 19, 2] } else { [2, 1, 12] };
        format!(
            "{},{},1,9,0,{}",
            ix as f64 + 0.5,
            iy as f64 + 0.5,
            counts[type_index] + node.group + type_index
        )
    })
}

fn typed_table(nodes: usize, cells: impl Fn(&Node, usize) -> String) -> String {
    table("type_id,", nodes, |node| {
        ["A", "B", "C"]
            .iter()
            .enumerate()
            .map(|(index, type_id)| format!("{type_id},{}", cells(node, index)))
            .collect()
    })
}
fn table(type_column: &str, nodes: usize, rows: impl Fn(&Node) -> Vec<String>) -> String {
    let mut csv = format!(
        "pattern_id,patient_id,group,cohort,node_id,{type_column}x_um,y_um,weight_um2,\
         window_area_um2,covariate,count,window_sha256,event_sha256\n"
    );
    for (group, group_id) in ["reference", "comparison"].into_iter().enumerate() {
        for patient in 0..4 {
            for pattern in 0..2 {
                for index in 0..nodes {
                    let node = Node {
                        group,
                        patient,
                        pattern,
                        index,
                    };
                    for row in rows(&node) {
                        writeln!(
                            csv,
                            "{group_id}-p{patient}-s{pattern},{group_id}-p{patient},{group_id},\
                             synthetic,q-{index},{row},{:064x},{:064x}",
                            group * 100 + patient * 10 + pattern + 1,
                            group * 1000 + patient * 100 + pattern + 1,
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
    csv
}
