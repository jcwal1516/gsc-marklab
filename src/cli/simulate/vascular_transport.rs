use std::path::PathBuf;

use marklab_simulation::{
    simulate_vascular_transport, UptakeCell, VascularTransportSpec, VesselSource,
};
use serde::Deserialize;

use crate::Result;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    grid_x: u32,
    grid_y: u32,
    spacing_x_um: f64,
    spacing_y_um: f64,
    initial_concentration_row_major: Vec<f64>,
    diffusion_um2_per_time_row_major: Vec<f64>,
    velocity_x_um_per_time_row_major: Vec<f64>,
    velocity_y_um_per_time_row_major: Vec<f64>,
    flow_approximation: String,
    vessel_sources: Vec<VesselSource>,
    uptake_cells: Vec<UptakeCell>,
}

/// Arguments of `marklab simulate vascular-transport`.
#[derive(clap::Args, Debug)]
pub struct VascularTransportArgs {
    /// JSON grid with concentration, diffusion and velocity fields, vessel sources, uptake cells.
    #[arg(long)]
    input: PathBuf,
    /// Simulation end time in the model's time units.
    #[arg(long)]
    final_time: f64,
    /// Simulation time step in the model's time units.
    #[arg(long)]
    time_step: f64,
    /// Oxygen level below which tissue is classified as hypoxic.
    #[arg(long)]
    hypoxia_threshold: f64,
    /// Number of simulation steps between retained state summaries.
    #[arg(long)]
    record_every_steps: u32,
    /// Upper bound on cell steps.
    #[arg(long)]
    maximum_cell_steps: u64,
    /// File to write the result to.
    #[arg(long)]
    out: PathBuf,
}

pub(crate) fn run(args: VascularTransportArgs) -> Result<()> {
    let VascularTransportArgs {
        input,
        final_time,
        time_step,
        hypoxia_threshold,
        record_every_steps,
        maximum_cell_steps,
        out,
    } = args;
    let bytes = super::read_input(&input, "vascular transport")?;
    let input: Input = serde_json::from_slice(&bytes)?;
    let result = simulate_vascular_transport(VascularTransportSpec {
        grid_x: input.grid_x,
        grid_y: input.grid_y,
        spacing_x_um: input.spacing_x_um,
        spacing_y_um: input.spacing_y_um,
        initial_concentration_row_major: input.initial_concentration_row_major,
        diffusion_um2_per_time_row_major: input.diffusion_um2_per_time_row_major,
        velocity_x_um_per_time_row_major: input.velocity_x_um_per_time_row_major,
        velocity_y_um_per_time_row_major: input.velocity_y_um_per_time_row_major,
        flow_approximation: input.flow_approximation,
        vessel_sources: input.vessel_sources,
        uptake_cells: input.uptake_cells,
        final_time,
        time_step,
        hypoxia_threshold,
        record_every_steps,
        maximum_cell_steps,
    });
    super::write_result(result, &out)
}
