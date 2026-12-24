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

use crate::common::{bounded_label, identifier_error};
use crate::errors::{MarklabError, Result};

fn require_identifiers<'a>(fields: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<()> {
    match fields.into_iter().find(|(_, value)| !bounded_label(value)) {
        Some((field, _)) => Err(MarklabError::Validation(identifier_error(field))),
        None => Ok(()),
    }
}
