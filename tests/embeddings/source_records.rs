#![allow(dead_code, reason = "each feature set uses a different part")]

use marklab::workflow::{
    ArtifactId, ArtifactKey, ArtifactLocator, ArtifactRecord, ArtifactRef, ArtifactSchema,
    LocalArtifactStore, StoreId,
};

pub(crate) fn draft_source_record(
    schema: &str,
    kind: &str,
    bytes: &[u8],
    dependencies: Vec<ArtifactId>,
) -> ArtifactRecord {
    ArtifactRecord::new(
        ArtifactRef::from_bytes(kind, bytes).expect("artifact content"),
        ArtifactSchema::new(schema, 1).expect("artifact schema"),
        None,
        dependencies,
        Default::default(),
        vec![ArtifactLocator::new(
            StoreId::new("fixture-source").expect("source store"),
            ArtifactKey::new(format!("fixtures/{schema}")).expect("source key"),
            None,
        )
        .expect("source locator")],
    )
    .expect("artifact record")
}

pub(crate) fn publish_source_record(
    store: &LocalArtifactStore,
    schema: &str,
    kind: &str,
    bytes: &[u8],
    dependencies: Vec<ArtifactId>,
) -> ArtifactRecord {
    let draft = draft_source_record(schema, kind, bytes, dependencies);
    store
        .publish(&draft, |writer| writer.write_all(bytes))
        .expect("publish artifact")
        .into_record()
}
