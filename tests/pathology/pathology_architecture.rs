use std::f64::consts::PI;

use serde_json::{json, Value};

fn polygon(left: f64, bottom: f64, right: f64, top: f64) -> Value {
    json!({"type":"MultiPolygon","coordinates":[[[[left,bottom],[right,bottom],
        [right,top],[left,top],[left,bottom]]]]})
}

fn recipe() -> Value {
    serde_json::from_str(include_str!(
        "../../examples/pathology-architecture/recipe.json"
    ))
    .unwrap()
}

fn analyze(input: &Value) -> Value {
    serde_json::to_value(
        marklab::pathology::analyze_pathology_architecture(&serde_json::to_vec(input).unwrap())
            .unwrap(),
    )
    .unwrap()
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("expected number, found {value}"))
}

fn close(value: &Value, expected: f64, tolerance: f64) {
    let observed = number(value);
    assert!(
        (observed - expected).abs() <= tolerance,
        "observed {observed}, expected {expected} +/- {tolerance}"
    );
}

fn class_band<'a>(band: &'a Value, class: &str) -> &'a Value {
    band["classes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["class"] == class)
        .unwrap()
}

#[test]
fn closed_bulk_front_bands_and_components_match_exact_square_geometry() {
    let result = analyze(&recipe());
    let slide = &result["slides"][0];
    let front = &slide["front"];
    assert_eq!(front["status"], "available");
    assert_eq!(front["bulk_component_count"], 1);
    // Closing a convex square returns it; fragments 105 um away close into a sub-minimum bulk.
    close(&front["bulk_area_um2"], 160_000.0, 1.0);
    close(&front["length_um"], 1600.0, 0.5);
    let bands = slide["bands"].as_array().unwrap();
    assert_eq!(bands.len(), 4);
    close(&bands[0]["tissue_area_um2"], 40_000.0, 1.0);
    close(
        &class_band(&bands[0], "glandular")["epithelial_area_um2"],
        30_000.0,
        1.0,
    );
    close(&bands[1]["tissue_area_um2"], 120_000.0, 1.0);
    close(
        &class_band(&bands[1], "glandular")["epithelial_area_um2"],
        120_000.0,
        1.0,
    );
    // Outer offsets of the derived front: length * d + pi * d^2, less the polygonal-arc
    // deficit (about 13.5 and 54 um2 for full circles of radius 100 and 200 um).
    let length = number(&front["length_um"]);
    close(
        &bands[2]["tissue_area_um2"],
        length * 100.0 + PI * 1e4,
        15.0,
    );
    close(
        &bands[3]["tissue_area_um2"],
        length * 100.0 + PI * 3e4,
        45.0,
    );
    close(
        &front["maximum_buffer_chord_error_um"],
        200.0 * (1.0 - 0.05f64.cos()),
        1e-12,
    );
    let fragments = class_band(&bands[3], "highly_fragmented");
    close(&fragments["epithelial_area_um2"], 200.0, 1e-6);
    assert_eq!(fragments["component_count"], 2);
    close(&fragments["median_component_area_um2"], 100.0, 1e-9);
    close(&fragments["normalized_component_area_entropy"], 1.0, 1e-12);
    assert_eq!(class_band(&bands[3], "unclassified")["component_count"], 0);

    let components = slide["components"].as_array().unwrap();
    assert_eq!(components.len(), 3);
    let gland = &components[0];
    assert_eq!(gland["class"], "glandular");
    close(&gland["area_um2"], 150_000.0, 1e-9);
    close(&gland["perimeter_um"], 2000.0, 1e-9);
    assert_eq!(gland["hole_count"], 1);
    assert_eq!(gland["lumen_count"], 1);
    close(
        &gland["isoperimetric_quotient"],
        4.0 * PI * 150_000.0 / 4e6,
        1e-12,
    );
    // Convex exterior and convex hole each turn by exactly 2*pi after smoothing.
    close(&gland["absolute_turning_rad"], 4.0 * PI, 1e-9);
    let (x, y) = (number(&gland["x_um"]), number(&gland["y_um"]));
    let inner = (x - 300.0).min(700.0 - x).min(y - 300.0).min(700.0 - y);
    close(&gland["signed_front_distance_um"], -inner, 0.01);
    for fragment in &components[1..] {
        assert_eq!(fragment["class"], "highly_fragmented");
        assert_eq!(fragment["lumen_count"], 0);
        close(&fragment["absolute_turning_rad"], 2.0 * PI, 1e-9);
        close(
            &fragment["signed_front_distance_um"],
            number(&fragment["x_um"]) - 700.0,
            0.01,
        );
        assert_eq!(fragment["band"], 3);
    }
    let pooled = 4.0 * PI
        / (number(&components[1]["curvature_contour_length_um"])
            + number(&components[2]["curvature_contour_length_um"]));
    close(&fragments["mean_absolute_curvature_per_um"], pooled, 1e-12);
}

#[test]
fn front_excludes_tissue_edges_and_declared_exclusions() {
    let mut input = recipe();
    input["slides"][0]["front_exclusions"] = polygon(250.0, 250.0, 350.0, 750.0);
    let front = &analyze(&input)["slides"][0]["front"];
    // Left side (400) and the first 50 um of the top and bottom sides are excluded.
    close(&front["length_um"], 1100.0, 0.5);

    let mut input = recipe();
    input["slides"][0]["window"] = polygon(300.0, 0.0, 1000.0, 1000.0);
    input["slides"][0]["architecture_regions"][0]["geometry"] = polygon(300.0, 290.0, 710.0, 710.0);
    input["slides"][0]["declared_front"] = Value::Null;
    let slide = &analyze(&input)["slides"][0];
    // The gland's left side is the tissue edge; 25 um of each adjacent side is within tolerance.
    close(&slide["front"]["length_um"], 1150.0, 0.5);
    assert!(number(&slide["front"]["bulk_area_um2"]) > 159_000.0);
}

/// Three isosceles triangles with 80 um legs, 120 degrees apart, each apex `apex_distance` from
/// (1000, 1000) and pointing at it. With apex turns near 60 degrees the facing sides of neighbours
/// are nearly parallel and about 173 um apart, so the 100 um closing joins them into one bulk of
/// about 44,000 um2. A dilation hole at the centre makes the erosion cut a disc of the closing
/// radius that reaches the bulk edge and leaves three components of about 16,500 um2 in all. The
/// round join at an apex is split into equal chords of about 0.05 rad, symmetric about the apex
/// direction: a turn of 1.05 rad gets 21 chords, centring one on that direction, and a turn of
/// 1.0 rad gets 20, putting a vertex there.
fn apex_triangle_front(apex_distance: f64, turn: f64) -> Value {
    let half_apex = 0.5 * (PI - turn);
    let triangles = (0..3)
        .map(|index| {
            let (out_y, out_x) = (0.5 * PI + 2.0 * PI * f64::from(index) / 3.0).sin_cos();
            let apex = [
                1000.0 + apex_distance * out_x,
                1000.0 + apex_distance * out_y,
            ];
            let base = |side: f64| {
                let (sin, cos) = (side * half_apex).sin_cos();
                [
                    apex[0] + 80.0 * (cos * out_x - sin * out_y),
                    apex[1] + 80.0 * (sin * out_x + cos * out_y),
                ]
            };
            json!([[apex, base(-1.0), base(1.0), apex]])
        })
        .collect::<Vec<_>>();
    let mut input = recipe();
    input["design"]["closing_radius_um"] = json!(100.0);
    input["design"]["minimum_bulk_area_um2"] = json!(100.0);
    let slide = &mut input["slides"][0];
    slide["window"] = polygon(200.0, 200.0, 1800.0, 1800.0);
    slide["epithelium"] = json!({"type": "MultiPolygon", "coordinates": triangles});
    slide["lumens"] = Value::Null;
    slide["architecture_regions"] = json!([]);
    slide["declared_front"] = Value::Null;
    slide["cells"] = json!([]);
    slide["spots"] = json!([]);
    analyze(&input)["slides"][0]["front"].clone()
}

#[test]
fn bulk_closing_fills_holes_opened_only_by_polygonal_arcs() {
    // The middle chord faces the centre 0.031 um inside the 100 um arc. Apexes 0.01 um inside the
    // closing radius are covered by the round dilation but leave a polygonal hole at the centre,
    // which the erosion used to grow into a cut. The bulk must match apexes 0.2 um inside, where
    // no hole opens.
    let artifact = apex_triangle_front(99.99, 1.05);
    let reference = apex_triangle_front(99.8, 1.05);
    assert_eq!(artifact["bulk_component_count"], 1);
    close(
        &artifact["bulk_area_um2"],
        number(&reference["bulk_area_um2"]),
        500.0,
    );
}

#[test]
fn bulk_closing_keeps_thin_holes_the_round_dilation_leaves_open() {
    // A vertex faces the centre, so there the polygonal arcs follow the round ones. Apexes 0.01 um
    // beyond the closing radius leave a hole thinner than the chord error that the round dilation
    // also leaves open, so the closing must cut the bulk as it does for apexes 0.2 um beyond.
    let thin = apex_triangle_front(100.01, 1.0);
    let clear = apex_triangle_front(100.2, 1.0);
    assert_eq!(thin["bulk_component_count"], 3);
    close(
        &thin["bulk_area_um2"],
        number(&clear["bulk_area_um2"]),
        500.0,
    );
}

#[test]
fn empty_bands_tolerate_overlay_rounding_of_wide_front_offsets() {
    // The whole bulk and host tissue lie within 2,000 um of the front, so both bands beyond
    // 2,000 um are empty. Each is the difference of two clipped offsets, and the overlay snaps
    // coordinates to a grid set by each offset's extent: the 20,000 um offset clipped the bulk
    // slightly smaller than the 2,000 um one, and the slide was rejected as non-monotone.
    let fixture: Value = serde_json::from_str(include_str!(
        "../fixtures/pathology_architecture/empty_outer_band_blob.json"
    ))
    .unwrap();
    let mut input = recipe();
    input["design"]["closing_radius_um"] = json!(100.0);
    input["design"]["minimum_bulk_area_um2"] = json!(500_000.0);
    input["design"]["tissue_edge_tolerance_um"] = json!(100.0);
    input["design"]["band_edges_um"] = json!([-20_000.0, -2_000.0, 0.0, 2_000.0, 20_000.0]);
    let slide = &mut input["slides"][0];
    slide["window"] = fixture["window"].clone();
    slide["epithelium"] = fixture["epithelium"].clone();
    slide["lumens"] = Value::Null;
    slide["architecture_regions"] = json!([]);
    slide["declared_front"] = Value::Null;
    slide["cells"] = json!([]);
    slide["spots"] = json!([]);
    let result = &analyze(&input)["slides"][0];
    let bulk = number(&result["front"]["bulk_area_um2"]);
    let bands = result["bands"].as_array().unwrap();
    assert_eq!(bands.len(), 4);
    close(&bands[0]["tissue_area_um2"], 0.0, 1.0);
    close(&bands[1]["tissue_area_um2"], bulk, 1.0);
    close(&bands[3]["tissue_area_um2"], 0.0, 1.0);
}

#[test]
fn declared_front_agreement_is_symmetric_and_sampled() {
    let front = &analyze(&recipe())["slides"][0]["front"];
    let agreement = &front["declared_agreement"];
    close(&agreement["declared_length_um"], 1640.0, 1e-9);
    let derived = &agreement["derived_to_declared"];
    close(&derived["mean_um"], 5.0, 0.02);
    close(&derived["maximum_um"], 5.0, 0.05);
    let declared = &agreement["declared_to_derived"];
    // Declared corners are 5*sqrt(2) from the derived corners.
    close(&declared["maximum_um"], 5.0 * 2f64.sqrt(), 0.05);
    assert!(number(&declared["mean_um"]) > 5.0 && number(&declared["mean_um"]) < 5.2);
    assert!(declared["samples"].as_u64().unwrap() >= 1640);
}

#[test]
fn unclassified_and_unavailable_states_stay_explicit() {
    let mut input = recipe();
    input["slides"][0]["architecture_regions"] = json!([]);
    input["slides"][0]["lumens"] = Value::Null;
    let slide = &analyze(&input)["slides"][0];
    assert!(slide["components"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| row["class"] == "unclassified" && row["lumen_count"].is_null()));
    let band = &slide["bands"][1];
    close(
        &class_band(band, "unclassified")["epithelial_area_um2"],
        120_000.0,
        1.0,
    );
    assert!(class_band(band, "unclassified")["lumen_containing_component_fraction"].is_null());
    assert_eq!(class_band(band, "glandular")["epithelial_area_um2"], 0.0);
    assert!(class_band(band, "glandular")["median_component_area_um2"].is_null());

    let mut input = recipe();
    input["design"]["minimum_bulk_area_um2"] = json!(1e9);
    let slide = &analyze(&input)["slides"][0];
    assert_eq!(
        slide["front"]["status"],
        "unavailable_no_tumor_bulk_at_minimum_area"
    );
    assert_eq!(slide["bands"], json!([]));
    assert!(slide["front"]["declared_agreement"].is_null());
    assert!(slide["components"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| row["signed_front_distance_um"].is_null() && row["band"].is_null()));
}

#[test]
fn canonical_order_is_independent_of_input_order() {
    let original = analyze(&recipe());
    let mut reordered = recipe();
    reordered["slides"][0]["architecture_regions"]
        .as_array_mut()
        .unwrap()
        .reverse();
    reordered["slides"][0]["epithelium"]["coordinates"]
        .as_array_mut()
        .unwrap()
        .reverse();
    assert_eq!(original, analyze(&reordered));
}

#[test]
fn invalid_layers_and_designs_are_rejected() {
    type Mutation = Box<dyn Fn(&mut Value)>;
    let cases: Vec<(&str, Mutation)> = vec![
        (
            "overlapping regions",
            Box::new(|r| {
                r["slides"][0]["architecture_regions"][1]["geometry"] =
                    polygon(700.0, 460.0, 850.0, 530.0)
            }),
        ),
        (
            "epithelium outside tissue",
            Box::new(|r| r["slides"][0]["window"] = polygon(0.0, 0.0, 820.0, 1000.0)),
        ),
        (
            "lumen overlaps epithelium",
            Box::new(|r| r["slides"][0]["lumens"] = polygon(440.0, 440.0, 560.0, 560.0)),
        ),
        (
            "undeclared class",
            Box::new(|r| r["slides"][0]["architecture_regions"][0]["class"] = json!("cribriform")),
        ),
        (
            "duplicate region identity",
            Box::new(|r| r["slides"][0]["architecture_regions"][1]["id"] = json!("gland")),
        ),
        (
            "bands narrower than twice the boundary uncertainty",
            Box::new(|r| r["slides"][0]["boundary_uncertainty_um"] = json!(60.0)),
        ),
        (
            "declared front without provenance",
            Box::new(|r| {
                r.as_object_mut()
                    .unwrap()
                    .remove("declared_front")
                    .map(drop)
                    .unwrap()
            }),
        ),
        (
            "declared front outside tissue",
            Box::new(|r| {
                r["slides"][0]["declared_front"]["coordinates"][0][0] = json!([-5.0, 295.0])
            }),
        ),
        (
            "reserved class name",
            Box::new(|r| r["architecture"]["classes"][1] = json!("unclassified")),
        ),
        (
            "nonincreasing bands",
            Box::new(|r| r["design"]["band_edges_um"] = json!([0.0, 0.0])),
        ),
        (
            "nucleus minor axis above major axis",
            Box::new(|r| r["slides"][0]["cells"][0]["nucleus"]["minor_axis_um"] = json!(7.0)),
        ),
        (
            "cells without provenance",
            Box::new(|r| {
                r.as_object_mut()
                    .unwrap()
                    .remove("cells")
                    .map(drop)
                    .unwrap();
                r["design"].as_object_mut().unwrap().remove("budding");
            }),
        ),
        (
            "budding without a cells layer",
            Box::new(|r| {
                r.as_object_mut()
                    .unwrap()
                    .remove("cells")
                    .map(drop)
                    .unwrap();
                r["slides"][0]["cells"] = json!([]);
            }),
        ),
        (
            "duplicate cell location",
            Box::new(|r| {
                r["slides"][0]["cells"][1]["x_um"] = json!(690.0);
                r["slides"][0]["cells"][1]["y_um"] = json!(500.0);
            }),
        ),
        (
            "nonpositive spot diameter",
            Box::new(|r| r["slides"][0]["spots"][0]["diameter_um"] = json!(0.0)),
        ),
        (
            "spots without provenance",
            Box::new(|r| {
                r.as_object_mut()
                    .unwrap()
                    .remove("spots")
                    .map(drop)
                    .unwrap()
            }),
        ),
        (
            "raster pixel limit",
            Box::new(|r| r["limits"] = json!({"maximum_raster_pixels": 100})),
        ),
        (
            "geometry work limit",
            Box::new(|r| r["limits"] = json!({"maximum_geometry_work": 10})),
        ),
        (
            "memory budget above the host ceiling",
            Box::new(|r| r["limits"] = json!({"memory_budget_bytes": 1_u64 << 50})),
        ),
    ];
    for (name, mutate) in cases {
        let mut input = recipe();
        mutate(&mut input);
        assert!(
            marklab::pathology::analyze_pathology_architecture(
                &serde_json::to_vec(&input).unwrap()
            )
            .is_err(),
            "{name} was accepted"
        );
    }
}

#[test]
fn recipes_above_the_former_64_mib_cap_are_admitted() {
    // Every host admits at least 512 MiB, and the padded estimate stays inside the 2 GiB default budget.
    let input = recipe();
    let mut padded = serde_json::to_vec(&input).unwrap();
    padded.resize(64 * 1024 * 1024 + 1, b' ');
    let result = marklab::pathology::analyze_pathology_architecture(&padded).unwrap();
    assert_eq!(serde_json::to_value(result).unwrap(), analyze(&input));
}

#[test]
fn many_disjoint_jagged_regions_are_not_reported_as_overlapping() {
    // 64 disjoint tiles with jagged top edges, as when region tiles are clipped to a
    // tissue outline. Unioning them all loses more area to overlay rounding than the
    // overlap tolerance, so an overlap test based on that union rejected them.
    let mut input = recipe();
    let mut seed = 7_u64;
    let regions = input["slides"][0]["architecture_regions"]
        .as_array_mut()
        .unwrap();
    for i in 0..8_u8 {
        for j in 0..8_u8 {
            let left = 1000.25 + 501.0 * f64::from(i);
            let bottom = 1000.5 + 501.0 * f64::from(j);
            let mut ring = vec![json!([left, bottom]), json!([left + 500.0, bottom])];
            for k in (0..=16_u8).rev() {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let jitter = (seed >> 33) as f64 / f64::from(1_u32 << 31) * 7.3;
                ring.push(json!([
                    left + 500.0 * f64::from(k) / 16.0,
                    bottom + 500.0 - jitter
                ]));
            }
            ring.push(json!([left, bottom]));
            regions.push(json!({"id": format!("tile-{i}-{j}"), "class": "solid",
                "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]}}));
        }
    }
    let side = 1000.25 + 501.0 * 8.0 + 10.0;
    input["slides"][0]["window"] = polygon(0.0, 0.0, side, side);
    let slide = &analyze(&input)["slides"][0];
    assert!(slide["components"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["class"] == "glandular"));
}

fn square(left: f64, bottom: f64, side: f64) -> Value {
    json!([[
        [left, bottom],
        [left + side, bottom],
        [left + side, bottom + side],
        [left, bottom + side],
        [left, bottom]
    ]])
}

#[test]
fn nuclei_are_placed_in_components_and_report_shape_and_front_alignment() {
    let result = analyze(&recipe());
    let slide = &result["slides"][0];
    let summary = &slide["cell_summary"];
    assert_eq!(summary["cell_count"], 10);
    assert_eq!(summary["epithelial_cell_count"], 9);
    assert_eq!(summary["epithelial_cells_outside_epithelium"], 1);
    assert_eq!(summary["nucleus_count"], 2);
    let components = slide["components"].as_array().unwrap();
    assert_eq!(components[0]["epithelial_cell_count"], 6);
    assert_eq!(components[1]["epithelial_cell_count"], 1);
    let cells = slide["cells"].as_array().unwrap();
    let cell = |id: &str| cells.iter().find(|cell| cell["id"] == id).unwrap();
    assert_eq!(cell("g1")["component_id"], components[0]["id"]);
    assert_eq!(cell("g1")["class"], "glandular");
    assert!(cell("s1")["component_id"].is_null() && cell("o1")["class"].is_null());
    close(&cell("g1")["signed_front_distance_um"], -10.0, 0.01);
    let nucleus = &cell("g1")["nucleus"];
    close(&nucleus["circularity"], 4.0 * PI * 20.0 / 256.0, 1e-12);
    close(&nucleus["solidity"], 20.0 / 21.0, 1e-12);
    close(&nucleus["aspect_ratio"], 1.5, 1e-12);
    // A vertical nucleus is parallel to the right side and perpendicular to the bottom.
    close(&nucleus["front_alignment"], 1.0, 1e-9);
    close(&cell("g2")["nucleus"]["front_alignment"], -1.0, 1e-9);
    let nuclei = &class_band(&slide["bands"][1], "glandular")["epithelial_nuclei"];
    assert_eq!(nuclei["count"], 2);
    close(&nuclei["mean_front_alignment"], 0.0, 1e-9);
    close(&nuclei["mean_aspect_ratio"], 1.5, 1e-12);
    assert!(class_band(&slide["bands"][0], "glandular")["epithelial_nuclei"].is_null());
}

#[test]
fn buds_and_the_front_centred_hotspot_follow_the_itbcc_count() {
    let result = analyze(&recipe());
    let budding = &result["slides"][0]["budding"];
    assert_eq!(budding["status"], "available");
    // Each 10-um fragment holds one epithelial nucleus; the six-nucleus gland is not a bud.
    assert_eq!(budding["bud_count"], 2);
    assert_eq!(budding["buds_outside_bulk"], 2);
    let hotspot = &budding["hotspot"];
    assert_eq!(hotspot["bud_count"], 2);
    assert_eq!(hotspot["grade"], "Bd1");
    close(&hotspot["radius_um"], (0.785e6 / PI).sqrt(), 1e-9);
    assert_eq!(
        class_band(&result["slides"][0]["bands"][3], "highly_fragmented")["bud_count"],
        2
    );

    // Twelve 4-um buds 80 um outside the right side, 25 um apart, one nucleus each.
    let mut input = recipe();
    let slide = &mut input["slides"][0];
    let mut epithelium = vec![slide["epithelium"]["coordinates"][0].clone()];
    let mut cells = vec![];
    for k in 0..12 {
        let y = 320.0 + 25.0 * f64::from(k);
        epithelium.push(square(780.0, y - 2.0, 4.0));
        cells.push(json!({"id": format!("b{k:02}"), "x_um": 782.0, "y_um": y, "epithelial": true}));
    }
    slide["epithelium"]["coordinates"] = json!(epithelium);
    slide["cells"] = json!(cells);
    slide["architecture_regions"][1]["geometry"] = polygon(770.0, 300.0, 800.0, 620.0);
    let hotspot = |input: &Value| analyze(input)["slides"][0]["budding"]["hotspot"].clone();
    let field = hotspot(&input);
    assert_eq!(field["bud_count"], 12);
    assert_eq!(field["grade"], "Bd3");
    // The first maximal centre lies on the gland boundary, the only front.
    let center = field["center_um"].as_array().unwrap();
    let (x, y) = (number(&center[0]), number(&center[1]));
    let edge = (x - 300.0)
        .abs()
        .min((x - 700.0).abs())
        .min((y - 300.0).abs())
        .min((y - 700.0).abs());
    assert!(edge < 0.01 && (299.0..=701.0).contains(&x) && (299.0..=701.0).contains(&y));
    // A 100-um field 82 um from the bud column spans a 114.5-um chord: five buds.
    input["design"]["budding"]["hotspot_area_mm2"] = json!(PI * 1e4 / 1e6);
    let small = hotspot(&input);
    assert_eq!(small["bud_count"], 5);
    close(
        &small["bud_count_per_0_785_mm2"],
        5.0 * 0.785 / (PI * 1e-2),
        1e-9,
    );
    // Mucin within 5 um of three buds excludes them: nine remain in the 0.785-mm2 field.
    input["design"]["budding"]["hotspot_area_mm2"] = json!(0.785);
    input["slides"][0]["mucin"] = polygon(786.0, 315.0, 790.0, 380.0);
    let output = analyze(&input);
    let budding = &output["slides"][0]["budding"];
    assert_eq!(budding["mucin_excluded_candidates"], 3);
    assert_eq!(budding["hotspot"]["bud_count"], 9);
    assert_eq!(budding["hotspot"]["grade"], "Bd2");
}

#[test]
fn skeleton_branch_points_and_ends_match_known_shapes() {
    let mut input = recipe();
    input["design"]["minimum_bulk_area_um2"] = json!(1e9);
    input["design"]["branching"] = json!({"pixel_size_um": 1.0, "minimum_branch_length_um": 15.0});
    let slide = &mut input["slides"][0];
    slide["epithelium"] = json!({"type": "MultiPolygon", "coordinates": [
        [[[100,100],[200,100],[200,110],[100,110],[100,100]]],
        [[[300,145],[345,145],[345,100],[355,100],[355,145],[400,145],[400,155],[355,155],
          [355,200],[345,200],[345,155],[300,155],[300,145]]],
        [[[500,190],[545,190],[545,100],[555,100],[555,190],[600,190],[600,200],[500,200],
          [500,190]]],
        [[[700,100],[800,100],[800,200],[700,200],[700,100]],
         [[710,110],[710,190],[790,190],[790,110],[710,110]]]
    ]});
    slide["architecture_regions"] = json!([]);
    for field in ["lumens", "declared_front"] {
        slide[field] = Value::Null;
    }
    slide["cells"] = json!([]);
    let result = analyze(&input);
    let components = result["slides"][0]["components"].as_array().unwrap();
    let shape = |x: f64| {
        components
            .iter()
            .find(|row| (number(&row["x_um"]) - x).abs() < 60.0)
            .unwrap()
    };
    let counts = |row: &Value| {
        (
            row["branch_point_count"].clone(),
            row["end_point_count"].clone(),
        )
    };
    assert_eq!(counts(shape(150.0)), (json!(0), json!(2)), "bar");
    assert_eq!(counts(shape(350.0)), (json!(1), json!(4)), "plus");
    assert_eq!(counts(shape(550.0)), (json!(1), json!(3)), "T");
    assert_eq!(counts(shape(750.0)), (json!(0), json!(0)), "annulus");
    close(&shape(150.0)["skeleton_length_um"], 90.0, 3.0);
    close(&shape(750.0)["skeleton_length_um"], 360.0, 8.0);
    assert_eq!(
        result["slides"][0]["budding"]["status"],
        "unavailable_no_cells"
    );
}

#[test]
fn spots_report_tissue_bulk_and_class_cover_with_front_bands() {
    let result = analyze(&recipe());
    let order = result["class_order"].as_array().unwrap();
    let class = |name: &str| order.iter().position(|entry| entry == name).unwrap();
    let spots = result["slides"][0]["spots"].as_array().unwrap();
    let spot = |id: &str| spots.iter().find(|spot| spot["id"] == id).unwrap();
    let gland = spot("spot-gland");
    close(&gland["class_fractions"][class("glandular")], 1.0, 1e-12);
    close(&gland["tissue_fraction"], 1.0, 1e-12);
    close(&gland["tumor_bulk_fraction"], 1.0, 1e-12);
    close(&gland["signed_front_distance_um"], -50.0, 0.01);
    assert_eq!(gland["band"], 1);
    assert_eq!(gland["dominant_class"], "glandular");
    // A spot centred on the front is split by it.
    let front = spot("spot-front");
    close(&front["class_fractions"][class("glandular")], 0.5, 1e-3);
    close(&front["tumor_bulk_fraction"], 0.5, 1e-3);
    close(&front["signed_front_distance_um"], 0.0, 0.01);
    assert_eq!(front["band"], 2);
    let lumen = spot("spot-lumen");
    assert_eq!(lumen["epithelial_fraction"], 0.0);
    assert!(lumen["dominant_class"].is_null());
    close(&lumen["tumor_bulk_fraction"], 1.0, 1e-12);
    let edge = spot("spot-edge");
    close(&edge["tissue_fraction"], 0.5, 1e-3);
    assert!(edge["band"].is_null());
    let fragments = spot("spot-fragments");
    assert_eq!(fragments["dominant_class"], "highly_fragmented");
    let disk = PI * 27.5 * 27.5;
    let share = number(&fragments["class_fractions"][class("highly_fragmented")]);
    assert!(share > 100.0 / disk && share < 200.0 / disk, "{share}");
    close(&fragments["epithelial_fraction"], share, 1e-12);
}

#[cfg(feature = "cli")]
#[test]
fn cli_publishes_result_tables_and_overlays_atomically() {
    use assert_cmd::Command;
    use std::fs;
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("recipe.json");
    fs::write(&source, serde_json::to_vec(&recipe()).unwrap()).unwrap();
    let out = directory.path().join("output");
    let run = || {
        Command::cargo_bin("marklab")
            .unwrap()
            .args(["pathology", "architecture", "--recipe"])
            .arg(&source)
            .arg("--out")
            .arg(&out)
            .assert()
    };
    run().success();
    let result: Value =
        serde_json::from_slice(&fs::read(out.join("result.json")).unwrap()).unwrap();
    assert_eq!(result, analyze(&recipe()));
    let components = fs::read_to_string(out.join("components.csv")).unwrap();
    assert_eq!(components.lines().count(), 4);
    assert!(components.lines().nth(1).unwrap().contains("\"glandular\""));
    let cells = fs::read_to_string(out.join("cells.csv")).unwrap();
    assert_eq!(cells.lines().count(), 11);
    let spots = fs::read_to_string(out.join("spots.csv")).unwrap();
    assert_eq!(spots.lines().count(), 6);
    assert!(spots.lines().next().unwrap().ends_with("\"glandular_fraction\",\"solid_fraction\",\"moderately_fragmented_fraction\",\"highly_fragmented_fraction\",\"unclassified_fraction\""));
    let bands = fs::read_to_string(out.join("bands.csv")).unwrap();
    // Four bands times four declared classes plus unclassified, and a header.
    assert_eq!(bands.lines().count(), 21);
    let overlay: Value =
        serde_json::from_slice(&fs::read(out.join("slide-000-architecture.geojson")).unwrap())
            .unwrap();
    assert_eq!(
        overlay["features"][1]["properties"]["layer"],
        "invasive_front"
    );
    assert_eq!(overlay["features"].as_array().unwrap().len(), 5);
    let before = fs::read(out.join("result.json")).unwrap();
    run().failure();
    assert_eq!(fs::read(out.join("result.json")).unwrap(), before);
}
