use marklab_data::{CohortHierarchy, HierarchyId, HierarchyKind, PatchId, RegionId, SlideId};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum EmbeddingEntityKind {
    Patch,
    Region,
    Slide,
}

impl EmbeddingEntityKind {
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Patch => "patch",
            Self::Region => "region",
            Self::Slide => "slide",
        }
    }

    pub(crate) fn table_digest_domain(self) -> &'static [u8] {
        match self {
            Self::Patch => b"marklab-patch-embedding-logical-v1",
            Self::Region => b"marklab-region-embedding-logical-v1",
            Self::Slide => b"marklab-slide-embedding-logical-v1",
        }
    }
}

pub(crate) trait EntitySpec: Clone + Eq + Ord {
    const KIND: EmbeddingEntityKind;
    const EXPECTED_FORMAT: &'static str;
    const EXPECTED_DOMAIN: &'static [u8];

    fn as_str(&self) -> &str;
    fn parse(value: String) -> Result<Self, ()>;
    fn hierarchy_id(&self) -> HierarchyId;
}

macro_rules! impl_entity_spec {
    ($id:ty, $kind:ident, $expected_format:literal, $expected_domain:literal) => {
        impl EntitySpec for $id {
            const KIND: EmbeddingEntityKind = EmbeddingEntityKind::$kind;
            const EXPECTED_FORMAT: &'static str = $expected_format;
            const EXPECTED_DOMAIN: &'static [u8] = $expected_domain;

            fn as_str(&self) -> &str {
                self.as_str()
            }

            fn parse(value: String) -> Result<Self, ()> {
                Self::new(value).map_err(|_| ())
            }

            fn hierarchy_id(&self) -> HierarchyId {
                HierarchyId::from(self.clone())
            }
        }
    };
}

impl_entity_spec!(
    PatchId,
    Patch,
    "marklab.expected_patch_set",
    b"marklab-expected-patch-set-logical-v1"
);
impl_entity_spec!(
    RegionId,
    Region,
    "marklab.expected_region_set",
    b"marklab-expected-region-set-logical-v1"
);
impl_entity_spec!(
    SlideId,
    Slide,
    "marklab.expected_slide_set",
    b"marklab-expected-slide-set-logical-v1"
);

pub(super) fn belongs_to_slide(
    hierarchy: &CohortHierarchy,
    id: HierarchyId,
    slide: &HierarchyId,
) -> bool {
    if !hierarchy.contains(&id) {
        return false;
    }
    let mut current = &id;
    while current.kind() != HierarchyKind::Slide {
        let Some(parent) = hierarchy.parent(current) else {
            return false;
        };
        current = parent;
    }
    current == slide
}
