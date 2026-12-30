use crate::output::{CurveComparisonAvailability, CurveComparisonMethod, CurveComparisonResult};

const STANDARDIZED_DIFFERENCE_METRIC: &str = "max_abs_standardized_difference";

impl CurveComparisonResult {
    pub(crate) fn pooled_bin(
        comparison_name: &str,
        statistic: f64,
        p_value: f64,
        interpretation: String,
    ) -> Self {
        Self {
            comparison_name: comparison_name.to_owned(),
            method: CurveComparisonMethod::PooledBinPermutation,
            metric: STANDARDIZED_DIFFERENCE_METRIC.to_owned(),
            availability: CurveComparisonAvailability::Available,
            statistic: Some(statistic),
            unavailable_reason: None,
            pooled_bin_p_value: Some(p_value),
            margin: None,
            within_margin: None,
            interpretation,
        }
    }

    pub(crate) fn descriptive_margin(
        comparison_name: &str,
        statistic: f64,
        margin: Option<f64>,
        within_margin: Option<bool>,
        interpretation: String,
    ) -> Self {
        Self {
            comparison_name: comparison_name.to_owned(),
            method: CurveComparisonMethod::DescriptiveMargin,
            metric: STANDARDIZED_DIFFERENCE_METRIC.to_owned(),
            availability: CurveComparisonAvailability::Available,
            statistic: Some(statistic),
            unavailable_reason: None,
            pooled_bin_p_value: None,
            margin,
            within_margin,
            interpretation,
        }
    }

    pub(crate) fn insufficient_data(
        comparison_name: &str,
        method: CurveComparisonMethod,
        metric: &str,
        margin: Option<f64>,
        reason: String,
    ) -> Self {
        Self {
            comparison_name: comparison_name.to_owned(),
            method,
            metric: metric.to_owned(),
            availability: CurveComparisonAvailability::InsufficientData,
            statistic: None,
            unavailable_reason: Some(reason.clone()),
            pooled_bin_p_value: None,
            margin,
            within_margin: None,
            interpretation: reason,
        }
    }
}
