pub(crate) mod bond_order;
pub(crate) mod hyperuniformity;
pub(crate) mod kriging;
pub(crate) mod lacunarity;
pub(crate) mod landy_szalay;
pub(crate) mod mapper;
pub(crate) mod morisita;
pub(crate) mod mutual_information;
pub(crate) mod nematic;
pub(crate) mod partial_information;
pub(crate) mod surrogates;

use serde::de::DeserializeOwned;

use crate::common::{bounded_label, identifier_error};
use crate::errors::{MarklabError, Result};
use crate::{ObservationWindow2D, ObservationWindowLimits};

const MAXIMUM_INPUT_BYTES: usize = 16 * 1024 * 1024;

fn invalid(message: impl Into<String>) -> MarklabError {
    MarklabError::Validation(message.into())
}

fn parse_request<T: DeserializeOwned>(input: &[u8], subject: &str) -> Result<T> {
    if input.len() > MAXIMUM_INPUT_BYTES {
        return Err(invalid(format!("{subject} input exceeds 16 MiB")));
    }
    Ok(serde_json::from_slice(input)?)
}

fn request_window(geojson: &serde_json::Value) -> Result<ObservationWindow2D> {
    ObservationWindow2D::from_geojson_str(
        &serde_json::to_string(geojson)?,
        ObservationWindowLimits::default(),
    )
    .map_err(|error| invalid(error.to_string()))
}

fn valid_bin_edges(edges: &[f64], maximum: usize) -> bool {
    (2..=maximum).contains(&edges.len())
        && edges.iter().all(|edge| edge.is_finite())
        && edges[0] >= 0.0
        && edges.windows(2).all(|pair| pair[0] < pair[1])
}

fn require_identifiers<'a>(fields: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<()> {
    match fields.into_iter().find(|(_, value)| !bounded_label(value)) {
        Some((field, _)) => Err(invalid(identifier_error(field))),
        None => Ok(()),
    }
}

fn require_cell_ids<'a>(ids: impl IntoIterator<Item = &'a str>) -> Result<()> {
    require_identifiers(ids.into_iter().map(|id| ("cell id", id)))
}
