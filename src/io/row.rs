#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InternalControlState<'a> {
    Valid(&'a str),
    Invalid(&'a str),
    Missing,
}

impl<'a> InternalControlState<'a> {
    pub(crate) fn from_optional(value: Option<&'a str>) -> Self {
        match value.map(str::trim) {
            None | Some("") => Self::Missing,
            Some(value) if value.eq_ignore_ascii_case("valid") => Self::Valid(value),
            Some(value) => Self::Invalid(value),
        }
    }

    pub(crate) fn is_valid(self) -> bool {
        matches!(self, Self::Valid(_))
    }

    pub(crate) fn label(self) -> Option<&'a str> {
        match self {
            Self::Valid(label) | Self::Invalid(label) => Some(label),
            Self::Missing => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArtifactFlags {
    artifact: Option<bool>,
    edge_artifact: Option<bool>,
    fold_artifact: Option<bool>,
}

impl ArtifactFlags {
    pub(crate) fn new(
        artifact: Option<bool>,
        edge_artifact: Option<bool>,
        fold_artifact: Option<bool>,
    ) -> Self {
        Self {
            artifact,
            edge_artifact,
            fold_artifact,
        }
    }

    pub(crate) fn is_available(self) -> bool {
        self.artifact.is_some() || self.edge_artifact.is_some() || self.fold_artifact.is_some()
    }

    pub(crate) fn is_excluded(self) -> bool {
        self.artifact.unwrap_or(false)
            || self.edge_artifact.unwrap_or(false)
            || self.fold_artifact.unwrap_or(false)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NonviableFlags {
    necrosis: Option<bool>,
    therapy_effect: Option<bool>,
}

impl NonviableFlags {
    pub(crate) fn new(necrosis: Option<bool>, therapy_effect: Option<bool>) -> Self {
        Self {
            necrosis,
            therapy_effect,
        }
    }

    pub(crate) fn is_available(self) -> bool {
        self.necrosis.is_some() || self.therapy_effect.is_some()
    }

    pub(crate) fn is_excluded(self) -> bool {
        self.necrosis.unwrap_or(false) || self.therapy_effect.unwrap_or(false)
    }
}

/// Text is borrowed from the decoded batch or record, because most of it repeats in every row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecodedCellRow<'a> {
    pub cell_id: Option<&'a str>,
    pub x_um: f64,
    pub y_um: f64,
    pub mark: u8,
    pub mark_probability: Option<f32>,
    pub tumor_probability: Option<f32>,
    pub nucleus_area_um2: Option<f32>,
    pub case_id: &'a str,
    pub timepoint: &'a str,
    pub protein: &'a str,
    pub internal_control: Option<InternalControlState<'a>>,
    pub slide_id: Option<&'a str>,
    pub section_id: Option<&'a str>,
    pub stain_batch: Option<&'a str>,
    pub block_id: Option<&'a str>,
    pub region_id: Option<&'a str>,
    pub slide_region: Option<&'a str>,
    pub histologic_compartment: Option<&'a str>,
    pub valid_tumor: bool,
    pub valid_ihc: bool,
    pub artifact_flags: ArtifactFlags,
    pub nonviable_flags: NonviableFlags,
    pub qc_bin: Option<u16>,
    pub component_id: Option<u32>,
    pub local_dab_od: Option<f32>,
    pub local_hematoxylin_od: Option<f32>,
}
