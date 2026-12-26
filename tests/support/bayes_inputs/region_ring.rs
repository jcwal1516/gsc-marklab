pub fn region_ring(regions: usize) -> (String, String) {
    let id = |index: usize| {
        let width = (regions - 1).to_string().len();
        format!("r{:0width$}", index % regions)
    };
    let mut region_csv = String::from("region_id\n");
    let mut edge_csv = String::from("source_region,target_region,weight\n");
    for index in 0..regions {
        region_csv.push_str(&format!("{}\n", id(index)));
        for neighbor in [index + regions - 1, index + 1] {
            edge_csv.push_str(&format!("{},{},1\n", id(index), id(neighbor)));
        }
    }
    (region_csv, edge_csv)
}
