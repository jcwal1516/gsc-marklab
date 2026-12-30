use std::{fs::File, path::Path};

use crate::{
    bounded_file::{self, BoundedFileError, BoundedReader},
    common::{bounded_label, identifier_error},
    errors::{MarklabError, Result},
    io::{bounded_input_error, MAXIMUM_CELL_TABLE_BYTES},
};

use super::{
    cell_validation::{validate_cell_id, validate_probability, validate_xy, validation_error},
    cells::{HeCell, IhcCell},
};

pub(crate) fn load_he_cell_table_csv(path: impl AsRef<Path>) -> Result<Vec<HeCell>> {
    let path = path.as_ref();
    read_bounded_csv(path, "H&E cell CSV", |mut reader| {
        let mut cells = Vec::new();
        for (index, row) in reader.deserialize().enumerate() {
            let row_number = index + 2;
            let cell: HeCell =
                row.map_err(|err| MarklabError::Schema(format!("invalid H&E cell row: {err}")))?;
            validate_cell_id(path, row_number, &cell.cell_id)?;
            validate_xy(path, row_number, Some(&cell.cell_id), cell.x_um, cell.y_um)?;
            if !cell.cell_type.as_deref().is_some_and(bounded_label) {
                return Err(validation_error(
                    path,
                    row_number,
                    Some(&cell.cell_id),
                    &identifier_error("H&E cell_type is required and"),
                ));
            }
            if cell.cell_type_probability.is_none() {
                return Err(validation_error(
                    path,
                    row_number,
                    Some(&cell.cell_id),
                    "cell_type_probability is required",
                ));
            }
            validate_probability(
                path,
                row_number,
                Some(&cell.cell_id),
                cell.cell_type_probability,
                "cell_type_probability",
            )?;
            cells.push(cell);
        }
        reject_duplicate_cell_ids(path, &cells, |cell| cell.cell_id.as_str())?;
        Ok(cells)
    })
}

pub(crate) fn load_ihc_cell_table_csv(path: impl AsRef<Path>) -> Result<Vec<IhcCell>> {
    let path = path.as_ref();
    read_bounded_csv(path, "IHC cell CSV", |mut reader| {
        let mut cells = Vec::new();
        for (index, row) in reader.deserialize().enumerate() {
            let row_number = index + 2;
            let cell: IhcCell =
                row.map_err(|err| MarklabError::Schema(format!("invalid IHC cell row: {err}")))?;
            validate_cell_id(path, row_number, &cell.cell_id)?;
            validate_xy(path, row_number, Some(&cell.cell_id), cell.x_um, cell.y_um)?;
            if let Some(mark) = cell.mmr_mark {
                if mark > 1 {
                    return Err(validation_error(
                        path,
                        row_number,
                        Some(&cell.cell_id),
                        "mmr_mark must be 0 or 1",
                    ));
                }
            }
            validate_probability(
                path,
                row_number,
                Some(&cell.cell_id),
                cell.mmr_probability,
                "mmr_probability",
            )?;
            if cell.mmr_mark.is_none() && cell.mmr_probability.is_none() {
                return Err(validation_error(
                    path,
                    row_number,
                    Some(&cell.cell_id),
                    "IHC row requires mmr_mark or mmr_probability",
                ));
            }
            cells.push(cell);
        }
        reject_duplicate_cell_ids(path, &cells, |cell| cell.cell_id.as_str())?;
        Ok(cells)
    })
}

pub(super) fn reject_duplicate_cell_ids<T>(
    path: &Path,
    cells: &[T],
    cell_id: impl Fn(&T) -> &str,
) -> Result<()> {
    let mut order = (0..cells.len()).collect::<Vec<_>>();
    // A stable sort reports the second occurrence at its original file position.
    order.sort_by(|left, right| cell_id(&cells[*left]).cmp(cell_id(&cells[*right])));
    for pair in order.windows(2) {
        let id = cell_id(&cells[pair[1]]);
        if cell_id(&cells[pair[0]]) == id {
            return Err(validation_error(
                path,
                pair[1] + 2,
                Some(id),
                &format!(
                    "cell_id is repeated; it first appears in row {}",
                    pair[0] + 2
                ),
            ));
        }
    }
    Ok(())
}

pub(super) fn read_bounded_csv<T>(
    path: &Path,
    label: &str,
    parse: impl FnOnce(csv::Reader<&mut BoundedReader<File>>) -> Result<T>,
) -> Result<T> {
    let mut stream =
        bounded_file::open_stream(path, MAXIMUM_CELL_TABLE_BYTES).map_err(|error| match error {
            BoundedFileError::Io(source) => MarklabError::Schema(format!(
                "failed to read {label} {}: {source}",
                path.display()
            )),
            other => bounded_input_error(path, label, other),
        })?;
    let parsed = parse(csv::Reader::from_reader(&mut stream));
    if stream.exceeded() {
        return Err(bounded_input_error(
            path,
            label,
            BoundedFileError::TooLarge {
                limit: MAXIMUM_CELL_TABLE_BYTES,
            },
        ));
    }
    parsed
}

#[cfg(test)]
mod tests {
    use super::load_he_cell_table_csv;
    use crate::MarklabError;

    #[test]
    fn a_missing_table_is_reported_with_its_path() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("absent.csv");

        let error = load_he_cell_table_csv(&path).expect_err("missing table");

        assert!(
            matches!(&error, MarklabError::Schema(message)
                if message.contains("H&E cell CSV") && message.contains(&path.display().to_string())),
            "{error}"
        );
    }
}
