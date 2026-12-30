use std::{collections::BTreeMap, path::Path};

use marklab::spatial::{ArbitraryWindowIppEvent, ArbitraryWindowIppQuadratureNode};
use marklab_bayes::json_sha256;
use serde::{Deserialize, Serialize};

use super::CliError;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MembershipRow {
    event_id: String,
    quadrature_node_id: String,
}

pub(super) struct PreparedEventMembership {
    pub(super) digest: String,
    pub(super) observed_node_counts: Vec<u64>,
}

pub(super) fn prepare(
    path: &Path,
    events: &[ArbitraryWindowIppEvent],
    quadrature: &[ArbitraryWindowIppQuadratureNode],
) -> Result<PreparedEventMembership, CliError> {
    let bytes = super::read_input(
        path,
        "arbitrary-window event membership must be a regular file within 16 MiB",
    )?;
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(bytes.as_slice());
    let mut rows = reader
        .deserialize()
        .collect::<Result<Vec<MembershipRow>, _>>()?;
    // The canonical events are sorted by ID, and the digest covers this order.
    rows.sort_by(|left, right| left.event_id.cmp(&right.event_id));
    if rows.len() != events.len() || rows.len() > 100_000 {
        return Err(CliError::Input(
            "exact-window event membership must contain every event once within 100000 rows".into(),
        ));
    }
    let node_indices = quadrature
        .iter()
        .enumerate()
        .map(|(index, node)| (node.node_id.as_str(), index))
        .collect::<BTreeMap<_, _>>();
    let mut counts = vec![0_u64; node_indices.len()];
    for (event, row) in events.iter().zip(&rows) {
        if event.event_id != row.event_id {
            return Err(CliError::Input(
                "exact-window membership event identities differ from canonical events".into(),
            ));
        }
        let index = node_indices
            .get(row.quadrature_node_id.as_str())
            .ok_or_else(|| {
                CliError::Input(format!(
                    "exact-window event {} references absent quadrature node {}",
                    row.event_id, row.quadrature_node_id
                ))
            })?;
        counts[*index] += 1;
    }
    Ok(PreparedEventMembership {
        digest: json_sha256(&rows)?,
        observed_node_counts: counts,
    })
}

pub(super) fn physical_neighbor_pairs(
    quadrature: &[ArbitraryWindowIppQuadratureNode],
    radius_um: f64,
) -> Result<Vec<[usize; 2]>, CliError> {
    if !radius_um.is_finite() || radius_um <= 0.0 {
        return Err(CliError::Input(
            "exact-window physical neighbor radius must be positive and finite".into(),
        ));
    }
    let radius_squared = radius_um * radius_um;
    let mut pairs = Vec::new();
    for left in 0..quadrature.len() {
        for right in (left + 1)..quadrature.len() {
            let dx = quadrature[left].x_um - quadrature[right].x_um;
            let dy = quadrature[left].y_um - quadrature[right].y_um;
            let distance_squared = dx.mul_add(dx, dy * dy);
            if !distance_squared.is_finite() {
                return Err(CliError::Input(
                    "exact-window physical neighbor distance is non-finite".into(),
                ));
            }
            if distance_squared <= radius_squared {
                pairs.push([left, right]);
            }
        }
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membership_rows_match_events_by_id_in_any_file_order() {
        let events = ["e1", "e10", "e2"].map(|event_id| ArbitraryWindowIppEvent {
            event_id: event_id.into(),
            x_um: 0.5,
            y_um: 0.5,
            covariate: 0.0,
            offset: 0.0,
        });
        let quadrature = ["left", "right"].map(|node_id| ArbitraryWindowIppQuadratureNode {
            node_id: node_id.into(),
            x_um: 0.5,
            y_um: 0.5,
            weight_um2: 1.0,
            covariate: 0.0,
            offset: 0.0,
        });
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("membership.csv");
        let read = |rows: &str| {
            std::fs::write(&path, format!("event_id,quadrature_node_id\n{rows}")).unwrap();
            prepare(&path, &events, &quadrature)
        };
        for rows in [
            "e1,left\ne10,right\ne2,left\n",
            "e1,left\ne2,left\ne10,right\n",
        ] {
            let membership = read(rows).unwrap();
            assert_eq!(membership.observed_node_counts, [2, 1]);
            // shasum -a 256 of the compact JSON rows in event_id order.
            assert_eq!(
                membership.digest,
                "4fab82342f07c95f61153a3ed34f0f8aead67529334bc820cd4718b3e33d2531"
            );
        }
        for rows in ["e1,left\ne1,left\ne2,left\n", "e1,left\ne2,left\ne3,left\n"] {
            assert!(matches!(read(rows), Err(CliError::Input(message))
                if message.contains("identities differ")));
        }
    }
}
