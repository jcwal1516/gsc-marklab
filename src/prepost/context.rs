use crate::{output::StatusFlag, PatientId};

pub(super) struct ComparisonContext {
    pub(super) anatomically_comparable: bool,
    pub(super) status_flags: Vec<StatusFlag>,
    pub(super) declared_patient_id: Option<String>,
}

impl ComparisonContext {
    /// A declared patient stands in for the case-ID match; protein and the `pre`/`post`
    /// timepoint labels must still match.
    pub(super) fn from_metadata(
        pre_case_id: &str,
        pre_timepoint: &str,
        pre_protein: &str,
        post_case_id: &str,
        post_timepoint: &str,
        post_protein: &str,
        declared_patient: Option<&PatientId>,
    ) -> Self {
        let anatomically_comparable = (declared_patient.is_some() || pre_case_id == post_case_id)
            && pre_protein == post_protein
            && pre_timepoint.eq_ignore_ascii_case("pre")
            && post_timepoint.eq_ignore_ascii_case("post");
        let status_flags = (!anatomically_comparable)
            .then_some(StatusFlag::PrePostNotAnatomicallyComparable)
            .into_iter()
            .collect();
        Self {
            anatomically_comparable,
            status_flags,
            declared_patient_id: declared_patient.map(|patient| patient.as_str().to_owned()),
        }
    }

    pub(super) fn marked_interpretation(&self) -> String {
        if self.anatomically_comparable {
            self.comparable_text("The post-treatment section shows descriptive change in coarse-scale organization of the configured mark field compared with the pretreatment section.")
        } else {
            "The pre/post sections are not anatomically comparable; numeric deltas are emitted as diagnostics only.".into()
        }
    }

    pub(super) fn multimodal_interpretation(&self) -> String {
        if self.anatomically_comparable {
            self.comparable_text("The post-treatment section shows descriptive change in multimodal neighborhood organization compared with the pretreatment section.")
        } else {
            "The pre/post multimodal sections are not anatomically comparable; numeric deltas are emitted as diagnostics only.".into()
        }
    }

    /// `text`, followed by the caller's patient declaration when there is one.
    fn comparable_text(&self, text: &str) -> String {
        match &self.declared_patient_id {
            Some(patient) => format!(
                "{text} The pair is declared by the caller: both sections sample the same lesion of patient {patient}."
            ),
            None => text.into(),
        }
    }
}
