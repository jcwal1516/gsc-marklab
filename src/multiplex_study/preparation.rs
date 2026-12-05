use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use marklab_project::{ArtifactId, ArtifactRef, ContentDigest};

use crate::{
    autocorrelation::GlobalMoranWeightPolicy,
    bounded_file,
    common::bounded_label,
    geom::window::single_frame_registry,
    io::{bounded_input_error, MAXIMUM_SPECIFICATION_BYTES},
    marks::{AssayMarkDeclaration, AssayMarkValues, MarkTable, ScalarMarkColumn, ScalarMarkId},
    slide_cells::SlideCells,
    CellId, CoordinateFrameId, MarklabError, MeasurementStatus, ObservationWindow2D,
    ObservationWindowLimits, PatientId, Result, SlideId,
};

use super::{
    cell_table::{kind_name, read_cell_rows, NativeColumn},
    invalid,
    model::{
        binary_observation, category_code, CellTableSlide, Channel, ChannelKind, Recipe,
        RecipeSlide, Slide,
    },
};

pub(super) const MAXIMUM_RECIPE_BYTES: usize = 16 * 1024 * 1024;
const INLINE_SOURCE_KIND: &str = "application/vnd.marklab.multiplex-slide+json;version=1";
const FILE_SOURCE_KIND: &str = "application/vnd.marklab.multiplex-slide+json;version=2";
const SHARED_CELL_IDS: &str =
    "cell identities must be unique across the study; qualify source-local IDs with their slide";

pub(super) struct PreparedStudy {
    pub recipe: Recipe,
    pub recipe_digest: ContentDigest,
    pub slides: Vec<PreparedSlide>,
    pub selection: Vec<ScalarMarkId>,
    pub weight_policy: GlobalMoranWeightPolicy,
}

pub(super) struct PreparedSlide {
    pub source: SlideSource,
    pub source_artifact: ArtifactRef,
    pub panel_artifact: ArtifactRef,
    pub cells: SlideCells,
}

/// What a prepared slide was read from.
pub(super) enum SlideSource {
    Inline(Slide),
    Cells {
        slide: CellTableSlide,
        table: FileIdentity,
        mask: FileIdentity,
    },
}

/// The content digest and byte length of one file a slide was read from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FileIdentity {
    pub digest: ContentDigest,
    pub byte_len: u64,
}

impl SlideSource {
    pub fn group(&self) -> &str {
        match self {
            Self::Inline(slide) => &slide.group,
            Self::Cells { slide, .. } => &slide.group,
        }
    }

    /// The slide's source identity. An inline slide is its JSON (kind version 1, as always); a
    /// file-backed slide frames its JSON with its table's and mask's digests (kind version 2).
    pub fn artifact(&self) -> Result<ArtifactRef> {
        match self {
            Self::Inline(slide) => inline_artifact(slide),
            Self::Cells { slide, table, mask } => {
                let json = serde_json::to_vec(slide)?;
                let byte_len = u64::try_from(json.len())
                    .ok()
                    .and_then(|length| length.checked_add(table.byte_len))
                    .and_then(|length| length.checked_add(mask.byte_len))
                    .ok_or_else(|| invalid("slide source length overflow"))?;
                ArtifactRef::new(
                    FILE_SOURCE_KIND,
                    ContentDigest::from_framed([
                        json.as_slice(),
                        table.digest.as_bytes(),
                        mask.digest.as_bytes(),
                    ]),
                    byte_len,
                )
                .map_err(|error| invalid(error.to_string()))
            }
        }
    }
}

fn inline_artifact(slide: &Slide) -> Result<ArtifactRef> {
    ArtifactRef::from_bytes(INLINE_SOURCE_KIND, &serde_json::to_vec(slide)?)
        .map_err(|error| invalid(error.to_string()))
}

impl PreparedStudy {
    /// Read and admit a recipe. File-backed slides resolve their paths against `base`, the
    /// recipe's directory; without one only absolute paths can be read.
    pub fn from_json(bytes: &[u8], base: Option<&Path>) -> Result<Self> {
        if bytes.len() > MAXIMUM_RECIPE_BYTES {
            return Err(invalid("recipe exceeds 16 MiB"));
        }
        let mut recipe = Recipe::from_slice(bytes)?;
        let mut budget = validate_recipe(&recipe, bytes.len())?;
        let weight_policy = match recipe.design.weight_policy.as_str() {
            "binary_symmetric" => GlobalMoranWeightPolicy::BinarySymmetric,
            "binary_symmetric_including_isolates" => {
                GlobalMoranWeightPolicy::BinarySymmetricIncludingIsolates
            }
            "row_standardized" => GlobalMoranWeightPolicy::RowStandardized,
            _ => {
                return Err(invalid(
                    "weight_policy must be binary_symmetric, binary_symmetric_including_isolates or row_standardized",
                ))
            }
        };
        let selection = recipe
            .design
            .selected_channels
            .iter()
            .map(|id| ScalarMarkId::new(id).map_err(|error| invalid(error.to_string())))
            .collect::<Result<Vec<_>>>()?;
        let sources = std::mem::take(&mut recipe.slides);
        let mut slides = sources
            .into_iter()
            .map(|source| prepare_slide(source, &recipe, base, &mut budget))
            .collect::<Result<Vec<_>>>()?;
        if slides
            .iter()
            .any(|slide| matches!(slide.source, SlideSource::Cells { .. }))
        {
            let ids = |inline: bool| {
                slides
                    .iter()
                    .filter(move |slide| matches!(slide.source, SlideSource::Inline(_)) == inline)
                    .flat_map(|slide| slide.cells.cell_ids().iter().map(CellId::as_str))
            };
            check_cell_ids_across_slides(ids(true), ids(false))?;
        }
        slides.sort_by(|left, right| left.cells.slide_id().cmp(right.cells.slide_id()));
        Ok(Self {
            recipe,
            recipe_digest: ContentDigest::from_bytes(bytes),
            slides,
            selection,
            weight_policy,
        })
    }
}

/// Check the recipe and return what its file-backed slides may still retain.
fn validate_recipe(recipe: &Recipe, byte_count: usize) -> Result<CellBudget> {
    if recipe.format != "marklab.multiplex_study_recipe"
        || !matches!(recipe.version, 1 | 2)
        || !bounded_label(&recipe.study_id)
    {
        return Err(invalid(
            "expected a named marklab.multiplex_study_recipe version 1 or 2",
        ));
    }
    let design = &recipe.design;
    if design.missingness != "per_channel_complete_case"
        || design.patient_reduction != "equal_slide_mean"
        || design.exchangeability != "independent_patients"
    {
        return Err(invalid("this profile requires per_channel_complete_case, equal_slide_mean and independent_patients"));
    }
    if !design.radius_um.is_finite()
        || design.radius_um <= 0.0
        || !(design.alpha > 0.0 && design.alpha < 1.0)
        || design.permutations == 0
        || design.permutations > 100_000
    {
        return Err(invalid("invalid radius, alpha or permutation count"));
    }
    if !bounded_label(&design.group_a)
        || !bounded_label(&design.group_b)
        || design.group_a == design.group_b
    {
        return Err(invalid("two distinct bounded group labels are required"));
    }
    let channels = channel_panel(recipe)?;
    let selected = &design.selected_channels;
    if selected.is_empty()
        || selected.len() > 32
        || selected.iter().collect::<BTreeSet<_>>().len() != selected.len()
    {
        return Err(invalid(
            "select 1..=32 distinct quantitative or binary channels",
        ));
    }
    for id in selected {
        if channels
            .get(id)
            .is_none_or(|channel| channel.kind == ChannelKind::Categorical)
        {
            return Err(invalid(format!(
                "selected channel {id} is absent or nominal"
            )));
        }
    }
    channel_declarations(recipe)?;
    let limits = recipe.limits;
    if limits.maximum_rows_per_slide == 0
        || limits.maximum_rows_per_slide > 1_000_000
        || limits.maximum_total_rows == 0
        || limits.maximum_total_rows > 2_000_000
        || limits.maximum_directed_edges == 0
        || limits.maximum_directed_edges > 8_000_000
        || limits.maximum_edge_evaluations == 0
        || limits.maximum_edge_evaluations > 100_000_000
        || limits.maximum_memory_bytes == 0
        || limits.maximum_memory_bytes > 2 * 1024 * 1024 * 1024
    {
        return Err(invalid("resource limits exceed the fixed admitted bounds"));
    }
    let (total_rows, patient_groups) = slide_records(
        recipe,
        &channels,
        Some([&design.group_a, &design.group_b]),
        limits.maximum_rows_per_slide,
    )?;
    if total_rows > limits.maximum_total_rows {
        return Err(invalid("total cell rows exceed the study limit"));
    }
    for group in [&design.group_a, &design.group_b] {
        if patient_groups
            .values()
            .filter(|value| *value == &group)
            .count()
            < 2
        {
            return Err(invalid(
                "each group requires at least two declared independent patients",
            ));
        }
    }
    let inference_work = patient_groups
        .len()
        .checked_mul(selected.len())
        .and_then(|work| work.checked_mul(2))
        .and_then(|work| work.checked_mul(design.permutations + 1))
        .ok_or_else(|| invalid("patient inference work overflow"))?;
    if inference_work > 100_000_000 {
        return Err(invalid(
            "patient inference exceeds 100 million endpoint evaluations",
        ));
    }
    // Conservative admission accounting, not a measured allocator/RSS guarantee. Includes JSON
    // decoding, retained source + typed columns, coordinates, graph digest buffers and outputs.
    let retained = byte_count
        .checked_mul(16)
        .and_then(|bytes| {
            total_rows
                .checked_mul(128 + recipe.channels.len() * 32)
                .and_then(|rows| bytes.checked_add(rows))
        })
        .and_then(|bytes| {
            limits
                .maximum_directed_edges
                .checked_mul(96)
                .and_then(|edges| bytes.checked_add(edges))
        })
        .and_then(|bytes| bytes.checked_add(32 * 1024 * 1024))
        .ok_or_else(|| invalid("retained-memory estimate overflow"))?;
    if retained > limits.maximum_memory_bytes {
        return Err(invalid(format!(
            "retained-memory estimate {retained} exceeds budget {}",
            limits.maximum_memory_bytes
        )));
    }
    Ok(CellBudget::new(
        limits.maximum_rows_per_slide,
        limits.maximum_total_rows - total_rows,
        limits.maximum_memory_bytes - retained,
        recipe.channels.len(),
    ))
}

/// What file-backed slides may still retain. Each row is charged before it is kept: one row of
/// the slide's and the run's row limits, and the bytes the study's memory estimate charges a
/// row plus the row's cell-ID text.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(any(feature = "csv", feature = "parquet")),
    expect(dead_code, reason = "only the cell-table readers charge rows")
)]
pub(crate) struct CellBudget {
    rows_per_slide: usize,
    total_rows: usize,
    memory_bytes: usize,
    row_bytes: usize,
}

impl CellBudget {
    pub(crate) fn new(
        rows_per_slide: usize,
        total_rows: usize,
        memory_bytes: usize,
        channel_count: usize,
    ) -> Self {
        Self {
            rows_per_slide,
            total_rows,
            memory_bytes,
            row_bytes: channel_count.saturating_mul(32).saturating_add(128),
        }
    }

    /// Charge the `rows`th retained row of one slide, whose cell ID has `id_bytes` bytes.
    #[cfg_attr(
        not(any(feature = "csv", feature = "parquet")),
        expect(dead_code, reason = "only the cell-table readers charge rows")
    )]
    pub(crate) fn admit(&mut self, rows: usize, id_bytes: usize) -> Result<()> {
        if rows > self.rows_per_slide {
            return Err(MarklabError::Validation(format!(
                "retains more than {} cells",
                self.rows_per_slide
            )));
        }
        if self.total_rows == 0 {
            return Err(MarklabError::Validation(
                "file-backed slides retain more cells than the total row limit".into(),
            ));
        }
        let charge = self.row_bytes.saturating_add(id_bytes);
        if charge > self.memory_bytes {
            return Err(MarklabError::Validation(
                "retained cells exceed the memory budget".into(),
            ));
        }
        self.total_rows -= 1;
        self.memory_bytes -= charge;
        Ok(())
    }
}

/// Reject a recipe whose slides `study` would reject: the channel and slide counts, channel
/// declarations, slide and patient identities, one group per patient, study-wide unique cell
/// IDs and each slide's exact channel set. The design checks (including that each slide's
/// group is one of the design's two) and the recipe's resource limits stay `study`'s own.
/// Run it before [`recipe_slide_cells`].
pub(crate) fn validate_recipe_slides(recipe: &Recipe) -> Result<()> {
    let channels = channel_panel(recipe)?;
    channel_declarations(recipe)?;
    slide_records(recipe, &channels, None, usize::MAX)?;
    Ok(())
}

/// The declared channels by ID, within the profile's channel and slide counts.
fn channel_panel(recipe: &Recipe) -> Result<BTreeMap<&String, &Channel>> {
    if recipe.channels.is_empty()
        || recipe.channels.len() > 64
        || recipe.slides.is_empty()
        || recipe.slides.len() > 1024
    {
        return Err(invalid(
            "this profile admits 1..=64 channels and 1..=1024 slides",
        ));
    }
    let channels = recipe
        .channels
        .iter()
        .map(|channel| (&channel.id, channel))
        .collect::<BTreeMap<_, _>>();
    if channels.len() != recipe.channels.len() {
        return Err(invalid("duplicate channel identity"));
    }
    Ok(channels)
}

fn channel_declarations(recipe: &Recipe) -> Result<()> {
    for channel in &recipe.channels {
        declaration(channel)?;
        if channel.kind != ChannelKind::Categorical && !channel.levels.is_empty() {
            return Err(invalid("only categorical channels declare a codebook"));
        }
    }
    Ok(())
}

/// Check each slide's identities, group (against `declared_groups` when given), cell IDs, row
/// count and channel set, or for a file-backed slide its column mapping. Returns the inline row
/// count and each patient's group.
fn slide_records<'a>(
    recipe: &'a Recipe,
    channels: &BTreeMap<&String, &Channel>,
    declared_groups: Option<[&String; 2]>,
    maximum_rows_per_slide: usize,
) -> Result<(usize, BTreeMap<&'a String, &'a String>)> {
    let mut total_rows = 0usize;
    let mut slide_ids = BTreeSet::new();
    let mut cell_ids = BTreeSet::new();
    let mut patient_groups = BTreeMap::new();
    for recipe_slide in &recipe.slides {
        let (slide_id, patient_id, group) = (
            recipe_slide.slide_id(),
            recipe_slide.patient_id(),
            recipe_slide.group(),
        );
        if !bounded_label(slide_id) || !bounded_label(patient_id) || !slide_ids.insert(slide_id) {
            return Err(invalid(
                "slide and patient identities must be bounded; slide IDs must be unique",
            ));
        }
        if declared_groups.is_some_and(|[group_a, group_b]| group != group_a && group != group_b) {
            return Err(invalid(format!("slide {slide_id} has an undeclared group")));
        }
        if patient_groups
            .insert(patient_id, group)
            .is_some_and(|previous| previous != group)
        {
            return Err(invalid("one patient has contradictory group labels"));
        }
        let slide = match recipe_slide {
            RecipeSlide::Inline(slide) => slide,
            RecipeSlide::Cells(slide) => {
                cell_table_columns(slide, channels)?;
                continue;
            }
        };
        let rows = slide.cell_ids.len();
        if slide.cell_ids.iter().any(|id| !cell_ids.insert(id)) {
            return Err(invalid(SHARED_CELL_IDS));
        }
        if rows > maximum_rows_per_slide || rows != slide.coordinates_um.len() {
            return Err(invalid(format!(
                "slide {} has mismatched or excessive coordinate rows",
                slide.slide_id
            )));
        }
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| invalid("row count overflow"))?;
        if slide.observations.len() != channels.len()
            || channels
                .keys()
                .any(|id| !slide.observations.contains_key(*id))
        {
            return Err(invalid("every slide must carry exactly the declared channels, using null for missing observations"));
        }
    }
    Ok((total_rows, patient_groups))
}

/// A file-backed slide maps every declared channel, and only those, to a native column of the
/// channel's kind.
fn cell_table_columns(
    slide: &CellTableSlide,
    channels: &BTreeMap<&String, &Channel>,
) -> Result<()> {
    let columns = &slide.cells.columns;
    if columns.len() != channels.len() || channels.keys().any(|id| !columns.contains_key(*id)) {
        return Err(invalid(format!(
            "slide {} must map exactly the declared channels to cell-table columns",
            slide.slide_id
        )));
    }
    for (id, column) in columns {
        let native = NativeColumn::parse(column).ok_or_else(|| {
            invalid(format!(
                "slide {} maps channel {id} to {column}, which is not a mappable cell-table column",
                slide.slide_id
            ))
        })?;
        let kind = channels[id].kind;
        if native.kind() != kind {
            return Err(invalid(format!(
                "slide {} maps the {} channel {id} to the {} column {column}",
                slide.slide_id,
                kind_name(kind),
                kind_name(native.kind())
            )));
        }
    }
    Ok(())
}

/// Reject a file-backed slide's cell ID that an inline slide also holds. File-backed IDs cannot
/// repeat each other: each carries its own slide's prefix.
pub(crate) fn check_cell_ids_across_slides<'a>(
    inline: impl IntoIterator<Item = &'a str>,
    file_backed: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    let inline = inline.into_iter().collect::<BTreeSet<_>>();
    if file_backed.into_iter().any(|id| inline.contains(id)) {
        return Err(invalid(SHARED_CELL_IDS));
    }
    Ok(())
}

fn prepare_slide(
    source: RecipeSlide,
    recipe: &Recipe,
    base: Option<&Path>,
    budget: &mut CellBudget,
) -> Result<PreparedSlide> {
    let (source, source_artifact, cells) = match source {
        RecipeSlide::Inline(slide) => {
            let source_artifact = inline_artifact(&slide)?;
            let cells = recipe_slide_cells(
                &slide,
                &recipe.channels,
                recipe.limits.maximum_rows_per_slide,
            )?;
            (SlideSource::Inline(slide), source_artifact, cells)
        }
        RecipeSlide::Cells(slide) => {
            let file = file_slide_cells(&slide, &recipe.channels, base, budget)?;
            let source = SlideSource::Cells {
                slide,
                table: file.table,
                mask: file.mask,
            };
            let source_artifact = source.artifact()?;
            (source, source_artifact, file.cells)
        }
    };
    let panel_artifact = cells
        .marks()
        .declared_artifact_ref(cells.slide_id(), cells.frame_id())
        .map_err(|error| invalid(error.to_string()))?;
    Ok(PreparedSlide {
        source,
        source_artifact,
        panel_artifact,
        cells,
    })
}

/// One inline slide of a recipe that passed [`validate_recipe_slides`], as typed cells whose
/// mark table holds every declared channel. `maximum_rows` bounds that table.
pub(crate) fn recipe_slide_cells(
    source: &Slide,
    channels: &[Channel],
    maximum_rows: usize,
) -> Result<SlideCells> {
    let framed = framed_window(
        &source.slide_id,
        &source.coordinate_frame_id,
        &serde_json::to_string(&source.window)?,
    )?;
    slide_cells(
        (&source.slide_id, &source.patient_id),
        framed,
        SlideRows {
            cell_ids: &source.cell_ids,
            coordinates_um: &source.coordinates_um,
            observations: &source.observations,
        },
        channels,
        (maximum_rows, MAXIMUM_RECIPE_BYTES),
    )
}

/// A file-backed slide's cells, with the mask text and the identities of both files.
pub(crate) struct FileSlideCells {
    pub cells: SlideCells,
    pub mask_geojson: String,
    pub table: FileIdentity,
    pub mask: FileIdentity,
}

/// One file-backed slide of a recipe that passed [`validate_recipe_slides`]. Its mask, bound to
/// the slide's frame under the study's window limits, is the window; its table's rows are kept
/// as `analyze` keeps them inside that mask and charged to `budget`. Paths resolve against
/// `base`, the recipe's directory; without one only absolute paths are read. Each file is read
/// once for its digest and once to decode it, through one open handle.
pub(crate) fn file_slide_cells(
    slide: &CellTableSlide,
    channels: &[Channel],
    base: Option<&Path>,
    budget: &mut CellBudget,
) -> Result<FileSlideCells> {
    let table_path = resolve(base, slide, "cell table", &slide.cells.path)?;
    let mask_path = resolve(base, slide, "mask", &slide.cells.mask)?;
    let table_error =
        |error| slide_error(slide, &format!("cell table {}", slide.cells.path), error);
    crate::io::cell_table_source_name(&table_path).map_err(table_error)?;
    let mask_bytes =
        bounded_file::read(&mask_path, MAXIMUM_SPECIFICATION_BYTES).map_err(|error| {
            slide_error(
                slide,
                "mask",
                bounded_input_error(&mask_path, "file", error),
            )
        })?;
    let mask = FileIdentity {
        digest: ContentDigest::from_bytes(&mask_bytes),
        byte_len: mask_bytes.len() as u64,
    };
    let mask_geojson = String::from_utf8(mask_bytes).map_err(|_| {
        invalid(format!(
            "slide {} mask {} must be UTF-8 GeoJSON",
            slide.slide_id, slide.cells.mask
        ))
    })?;
    let (frame, window) =
        framed_window(&slide.slide_id, &slide.coordinate_frame_id, &mask_geojson)?;
    let (rows, table) =
        read_cell_rows(slide, &table_path, &window, channels, budget).map_err(table_error)?;
    let cells = slide_cells(
        (&slide.slide_id, &slide.patient_id),
        (frame, window),
        SlideRows {
            cell_ids: &rows.cell_ids,
            coordinates_um: &rows.coordinates_um,
            observations: &rows.observations,
        },
        channels,
        (budget.rows_per_slide, usize::MAX),
    )?;
    Ok(FileSlideCells {
        cells,
        mask_geojson,
        table,
        mask,
    })
}

/// A file-backed slide's retained rows, sorted by qualified cell ID.
pub(crate) struct CellRows {
    pub cell_ids: Vec<String>,
    pub coordinates_um: Vec<[f64; 2]>,
    pub observations: BTreeMap<String, Vec<Option<f64>>>,
}

/// One slide's rows: cell IDs, coordinates and each channel's observations.
struct SlideRows<'a> {
    cell_ids: &'a [String],
    coordinates_um: &'a [[f64; 2]],
    observations: &'a BTreeMap<String, Vec<Option<f64>>>,
}

fn resolve(base: Option<&Path>, slide: &CellTableSlide, what: &str, path: &str) -> Result<PathBuf> {
    let path = Path::new(path);
    match base {
        Some(base) => Ok(base.join(path)),
        None if path.is_absolute() => Ok(path.to_path_buf()),
        None => Err(invalid(format!(
            "slide {} {what} path {} is relative, but this recipe was not read from a file to resolve it against; give an absolute path",
            slide.slide_id,
            path.display()
        ))),
    }
}

/// The directory a recipe file's relative cell-table and mask paths resolve against: the
/// directory holding the recipe.
pub(crate) fn recipe_directory(recipe: &Path) -> &Path {
    recipe.parent().unwrap_or_else(|| Path::new("."))
}

/// A failure reading one of `slide`'s files, worded with the slide and the file's role.
fn slide_error(slide: &CellTableSlide, file: &str, error: MarklabError) -> MarklabError {
    let reason = match error {
        MarklabError::Schema(reason)
        | MarklabError::Validation(reason)
        | MarklabError::Geometry(reason) => reason,
        other => other.to_string(),
    };
    invalid(format!("slide {} {file}: {reason}", slide.slide_id))
}

/// The slide's frame and its window, bound to that frame under the study's window limits.
fn framed_window(
    slide_id: &str,
    frame_id: &str,
    geojson: &str,
) -> Result<(CoordinateFrameId, ObservationWindow2D)> {
    let frame = CoordinateFrameId::new(frame_id).map_err(|error| invalid(error.to_string()))?;
    let registry = single_frame_registry(&frame).map_err(|error| invalid(error.to_string()))?;
    let window = ObservationWindow2D::framed_from_geojson_str(
        geojson,
        ObservationWindowLimits::new(1024 * 1024, 1024, 4096, 100_000, 1_000_000)
            .map_err(|error| invalid(error.to_string()))?,
        &registry,
        frame.clone(),
    )
    .map_err(|error| invalid(format!("slide {slide_id} window: {error}")))?;
    Ok((frame, window))
}

/// Typed cells from one slide's rows; `(maximum rows, maximum cell-ID text bytes)` bound the
/// mark table.
fn slide_cells(
    (slide_id, patient_id): (&str, &str),
    (frame, window): (CoordinateFrameId, ObservationWindow2D),
    rows: SlideRows<'_>,
    channels: &[Channel],
    (maximum_rows, maximum_id_text_bytes): (usize, usize),
) -> Result<SlideCells> {
    let ids = rows
        .cell_ids
        .iter()
        .map(|id| CellId::new(id).map_err(|error| invalid(error.to_string())))
        .collect::<Result<Vec<_>>>()?;
    let mut columns = Vec::with_capacity(channels.len());
    for channel in channels {
        let observations = &rows.observations[&channel.id];
        let values = match channel.kind {
            ChannelKind::Continuous => AssayMarkValues::Continuous(observations.clone()),
            ChannelKind::Binary => AssayMarkValues::Binary(
                observations
                    .iter()
                    .map(|value| match value {
                        None => Ok(None),
                        Some(value) => binary_observation(*value).map(Some).ok_or_else(|| {
                            invalid(format!(
                                "channel {} requires binary zero/one or null",
                                channel.id
                            ))
                        }),
                    })
                    .collect::<Result<Vec<_>>>()?,
            ),
            ChannelKind::Categorical => AssayMarkValues::Categorical {
                levels: channel.levels.clone(),
                values: observations
                    .iter()
                    .map(|value| match value {
                        None => Ok(None),
                        Some(value) => category_code(*value, channel.levels.len())
                            .map(Some)
                            .ok_or_else(|| {
                                invalid(format!(
                                    "channel {} has an invalid category code",
                                    channel.id
                                ))
                            }),
                    })
                    .collect::<Result<Vec<_>>>()?,
            },
        };
        columns.push(
            ScalarMarkColumn::assay(declaration(channel)?, values).map_err(|error| {
                invalid(format!("slide {slide_id} channel {}: {error}", channel.id))
            })?,
        );
    }
    let marks = MarkTable::new(ids, columns, maximum_rows, maximum_id_text_bytes)
        .map_err(|error| invalid(format!("slide {slide_id}: {error}")))?;
    let typed_slide_id = SlideId::new(slide_id).map_err(|error| invalid(error.to_string()))?;
    let patient_id = PatientId::new(patient_id).map_err(|error| invalid(error.to_string()))?;
    let (x, y) = rows
        .coordinates_um
        .iter()
        .map(|point| (point[0], point[1]))
        .unzip();
    SlideCells::new(patient_id, typed_slide_id, frame, window, x, y, marks)
        .map_err(|error| invalid(format!("slide {slide_id}: {error}")))
}

fn declaration(channel: &Channel) -> Result<AssayMarkDeclaration> {
    if !bounded_label(&channel.provenance) {
        return Err(invalid(
            "every channel requires bounded assay/processing provenance",
        ));
    }
    let status = match channel.measurement_status.as_str() {
        "measured" => MeasurementStatus::Measured,
        "imported_prediction" => MeasurementStatus::ImportedPrediction,
        "morphology_prediction" => MeasurementStatus::MorphologyPrediction,
        _ => return Err(invalid("channel measurement_status must be measured, imported_prediction or morphology_prediction")),
    };
    let provenance =
        ArtifactId::from_str(&ContentDigest::from_bytes(channel.provenance.as_bytes()).to_string())
            .map_err(|error| invalid(error.to_string()))?;
    AssayMarkDeclaration::new(
        ScalarMarkId::new(&channel.id).map_err(|error| invalid(error.to_string()))?,
        &channel.label,
        &channel.unit,
        status,
        provenance,
    )
    .map_err(|error| invalid(error.to_string()))
}
