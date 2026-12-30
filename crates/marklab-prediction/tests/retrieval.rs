use marklab_prediction::{
    build_region_retrieval_index, retrieve_analogous_regions, QueryRegion, RetrievalLeakagePolicy,
    TrainingRegion,
};

const PROVENANCE: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn inputs(extra: bool) -> (Vec<TrainingRegion>, Vec<String>, QueryRegion) {
    let mut names = vec!["embedding_a".to_owned(), "embedding_b".to_owned()];
    if extra {
        names.push("embedding_c".to_owned());
    }
    let training = (0..8)
        .map(|index| {
            let mut embedding = vec![(index as f64 * 0.9).sin(), (index as f64 * 0.4).cos() * 2.0];
            if extra {
                embedding.push(5.0);
            }
            TrainingRegion {
                region_id: format!("r{index}"),
                patient_id: format!("p{}", index % 4),
                site_id: format!("s{}", index % 2),
                split: "train".into(),
                domain: "he".into(),
                provenance_sha256: PROVENANCE.into(),
                embedding,
            }
        })
        .collect();
    let mut embedding = vec![0.3, -0.7];
    if extra {
        embedding.push(9.0);
    }
    let query = QueryRegion {
        region_id: "q".into(),
        patient_id: "p9".into(),
        site_id: "s0".into(),
        domain: "he".into(),
        provenance_sha256: PROVENANCE.into(),
        embedding,
    };
    (training, names, query)
}

#[test]
fn a_feature_constant_on_the_training_regions_adds_nothing_to_distances() {
    let run = |extra| {
        let (training, names, query) = inputs(extra);
        let index = build_region_retrieval_index(training, names, 10_000).unwrap();
        retrieve_analogous_regions(index, query, 3, RetrievalLeakagePolicy::ExcludeSamePatient)
            .unwrap()
    };
    let (with_extra, without) = (run(true), run(false));
    assert_eq!(with_extra.index.inactive_features, vec!["embedding_c"]);
    assert!(without.index.inactive_features.is_empty());
    assert_eq!(with_extra.ood_score.to_bits(), without.ood_score.to_bits());
    assert_eq!(
        with_extra.eligible_candidate_count,
        without.eligible_candidate_count
    );
    for (left, right) in with_extra.matches.iter().zip(&without.matches) {
        assert_eq!(left.region_id, right.region_id);
        assert_eq!(left.distance.to_bits(), right.distance.to_bits());
        assert_eq!(
            left.component_squared_contributions[..2],
            right.component_squared_contributions[..]
        );
        assert_eq!(left.component_squared_contributions[2], 0.0);
    }
    let serialized = serde_json::to_value(&with_extra).unwrap();
    assert_eq!(
        serialized["index"]["inactive_features"],
        serde_json::json!(["embedding_c"])
    );
    assert!(serde_json::to_value(&without).unwrap()["index"]
        .get("inactive_features")
        .is_none());
}

#[test]
fn an_index_without_an_active_feature_is_rejected() {
    let (mut training, names, _) = inputs(false);
    for region in &mut training {
        region.embedding = vec![1.0, 1.0 + 1e-13];
    }
    let error = build_region_retrieval_index(training, names, 10_000).expect_err("constant");
    assert!(
        error
            .to_string()
            .contains("every retrieval feature must vary"),
        "{error}"
    );
}

#[test]
fn a_padded_query_identity_cannot_slip_past_the_leakage_policy() {
    for field in ["region_id", "patient_id", "site_id"] {
        let (training, names, mut query) = inputs(false);
        let index = build_region_retrieval_index(training, names, 10_000).unwrap();
        let value = match field {
            "region_id" => &mut query.region_id,
            "patient_id" => &mut query.patient_id,
            _ => &mut query.site_id,
        };
        *value = "p1 ".into();
        let error = retrieve_analogous_regions(
            index,
            query,
            3,
            RetrievalLeakagePolicy::ExcludeSamePatientAndSite,
        )
        .expect_err("padded identity");
        assert_eq!(
            error.to_string(),
            format!(
                "invalid region retrieval: query {field} {}",
                marklab_core::IDENTIFIER_RULE
            )
        );
    }
}
