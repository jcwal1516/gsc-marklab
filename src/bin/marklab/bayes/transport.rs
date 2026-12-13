use std::{collections::BTreeMap, path::Path};

use marklab_transport::{
    entropic_soft_assignment, sinkhorn_ot, unbalanced_sinkhorn, EntropicSoftAssignmentSpec,
    PartialTransportSpec, PartialTransportWorkerRequest, PartialTransportWorkerResult,
    SinkhornSpec, TransportError, TransportMass, UnbalancedSinkhornSpec,
};
use serde::{Deserialize, Serialize};

use super::cli_schema::EntropicSoftAssignmentArgs;
use super::cli_schema::PartialOtArgs;
use super::cli_schema::SinkhornOtArgs;
use super::cli_schema::UnbalancedSinkhornArgs;
use super::worker_identity;
use super::{embedding_spatial, exact_csv_rows, publish_json, run_worker, CliError};

#[derive(Deserialize)]
struct SourceRow {
    source_id: String,
    mass: f64,
}

#[derive(Deserialize)]
struct TargetRow {
    target_id: String,
    mass: f64,
}

#[derive(Deserialize)]
struct CostRow {
    source_id: String,
    target_id: String,
    cost: f64,
}

pub(super) fn run_sinkhorn(args: SinkhornOtArgs) -> Result<(), CliError> {
    let SinkhornOtArgs {
        source,
        target,
        cost,
        epsilon,
        tolerance,
        maximum_iterations,
        out,
    } = args;
    let inputs = TransportInputs::read(&source, &target, &cost)?;
    let result = sinkhorn_ot(SinkhornSpec {
        source: inputs.source,
        target: inputs.target,
        costs_row_major: inputs.costs_row_major,
        epsilon,
        tolerance,
        maximum_iterations,
    })
    .map_err(map)?;
    inputs.files.publish(&out, result)
}

pub(super) fn run_unbalanced(args: UnbalancedSinkhornArgs) -> Result<(), CliError> {
    let UnbalancedSinkhornArgs {
        source,
        target,
        cost,
        epsilon,
        tau_source,
        tau_target,
        tolerance,
        maximum_iterations,
        out,
    } = args;
    let inputs = TransportInputs::read(&source, &target, &cost)?;
    let result = unbalanced_sinkhorn(UnbalancedSinkhornSpec {
        source: inputs.source,
        target: inputs.target,
        costs_row_major: inputs.costs_row_major,
        epsilon,
        tau_source,
        tau_target,
        tolerance,
        maximum_iterations,
    })
    .map_err(map)?;
    inputs.files.publish(&out, result)
}

pub(super) fn run_soft_assignment(args: EntropicSoftAssignmentArgs) -> Result<(), CliError> {
    let EntropicSoftAssignmentArgs {
        source,
        target,
        cost,
        epsilon,
        dustbin_cost,
        tolerance,
        maximum_iterations,
        out,
    } = args;
    let inputs = TransportInputs::read(&source, &target, &cost)?;
    let result = entropic_soft_assignment(EntropicSoftAssignmentSpec {
        source: inputs.source,
        target: inputs.target,
        costs_row_major: inputs.costs_row_major,
        epsilon,
        dustbin_cost,
        tolerance,
        maximum_iterations,
    })
    .map_err(map)?;
    inputs.files.publish(&out, result)
}

pub(super) fn run_partial(args: PartialOtArgs) -> Result<(), CliError> {
    let PartialOtArgs {
        source,
        target,
        cost,
        transported_mass,
        epsilon,
        timeout_seconds,
        out,
    } = args;
    let inputs = TransportInputs::read(&source, &target, &cost)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker_name = "marklab_scipy_partial_transport_worker.py";
    let identity = worker_identity(repository, worker_name)?;
    let request = PartialTransportWorkerRequest::new(
        PartialTransportSpec {
            source: inputs.source,
            target: inputs.target,
            costs_row_major: inputs.costs_row_major,
            transported_mass,
            epsilon,
            timeout_seconds,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
    )?;
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = marklab_bayes::sha256_hex(&request_bytes);
    let result_bytes = run_worker(repository, worker_name, &request_bytes, timeout_seconds)?;
    let result: PartialTransportWorkerResult = serde_json::from_slice(&result_bytes)?;
    result.validate(&request, &request_sha256)?;
    publish_json(
        &out,
        &PartialOutput {
            format: "marklab.partial_ot",
            version: 1,
            source_sha256: marklab_bayes::sha256_hex(&inputs.files.source),
            target_sha256: marklab_bayes::sha256_hex(&inputs.files.target),
            cost_sha256: marklab_bayes::sha256_hex(&inputs.files.cost),
            backend: result.backend,
            request_sha256: result.request_sha256,
            optimizer: result.optimizer,
            plan: result.plan,
            source_marginals: result.source_marginals,
            target_marginals: result.target_marginals,
            transported_mass: result.transported_mass,
            unmatched_source_mass: result.unmatched_source_mass,
            unmatched_target_mass: result.unmatched_target_mass,
            transport_cost: result.transport_cost,
            entropy: result.entropy,
            regularized_objective: result.regularized_objective,
            maximum_constraint_violation: result.maximum_constraint_violation,
            constraint_status: result.constraint_status,
        },
    )
}

struct TransportInputs {
    source: Vec<TransportMass>,
    target: Vec<TransportMass>,
    costs_row_major: Vec<f64>,
    files: TransportFiles,
}

struct TransportFiles {
    source: Vec<u8>,
    target: Vec<u8>,
    cost: Vec<u8>,
}

impl TransportInputs {
    fn read(source: &Path, target: &Path, cost: &Path) -> Result<Self, CliError> {
        let files = TransportFiles {
            source: embedding_spatial::read(source)?,
            target: embedding_spatial::read(target)?,
            cost: embedding_spatial::read(cost)?,
        };
        let source = exact_csv_rows(
            &mut csv::Reader::from_reader(files.source.as_slice()),
            &["source_id", "mass"],
            "transport source header differs",
            None,
            |row: SourceRow| TransportMass {
                id: row.source_id,
                mass: row.mass,
            },
        )?;
        let target = exact_csv_rows(
            &mut csv::Reader::from_reader(files.target.as_slice()),
            &["target_id", "mass"],
            "transport target header differs",
            None,
            |row: TargetRow| TransportMass {
                id: row.target_id,
                mass: row.mass,
            },
        )?;
        let costs_row_major = read_costs(&files.cost, &source, &target)?;
        Ok(Self {
            source,
            target,
            costs_row_major,
            files,
        })
    }
}

impl TransportFiles {
    fn publish(&self, out: &Path, result: impl Serialize) -> Result<(), CliError> {
        publish_json(
            out,
            &Output {
                source_sha256: marklab_bayes::sha256_hex(&self.source),
                target_sha256: marklab_bayes::sha256_hex(&self.target),
                cost_sha256: marklab_bayes::sha256_hex(&self.cost),
                result,
            },
        )
    }
}

fn read_costs(
    bytes: &[u8],
    source: &[TransportMass],
    target: &[TransportMass],
) -> Result<Vec<f64>, CliError> {
    let mut costs = BTreeMap::new();
    let mut reader = csv::ReaderBuilder::new().flexible(false).from_reader(bytes);
    if !reader
        .headers()?
        .iter()
        .eq(["source_id", "target_id", "cost"])
    {
        return Err(CliError::Input("transport cost header differs".into()));
    }
    for row in reader.deserialize::<CostRow>() {
        let row = row?;
        if costs
            .insert((row.source_id, row.target_id), row.cost)
            .is_some()
        {
            return Err(CliError::Input("duplicate transport cost pair".into()));
        }
    }
    let matrix = source
        .iter()
        .flat_map(|source_row| {
            target.iter().map(|target_row| {
                costs
                    .get(&(source_row.id.clone(), target_row.id.clone()))
                    .copied()
                    .ok_or_else(|| CliError::Input("transport cost matrix is incomplete".into()))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if costs.len() != matrix.len() {
        return Err(CliError::Input(
            "transport cost matrix contains undeclared identities".into(),
        ));
    }
    Ok(matrix)
}

fn map(error: TransportError) -> CliError {
    CliError::Input(error.to_string())
}

#[derive(Serialize)]
struct Output<T> {
    source_sha256: String,
    target_sha256: String,
    cost_sha256: String,
    #[serde(flatten)]
    result: T,
}

#[derive(Serialize)]
struct PartialOutput {
    format: &'static str,
    version: u32,
    backend: marklab_bayes::WorkerBackend,
    source_sha256: String,
    target_sha256: String,
    cost_sha256: String,
    request_sha256: String,
    optimizer: marklab_transport::PartialTransportOptimizer,
    plan: Vec<marklab_transport::PartialTransportPlanEntry>,
    source_marginals: Vec<f64>,
    target_marginals: Vec<f64>,
    transported_mass: f64,
    unmatched_source_mass: Vec<f64>,
    unmatched_target_mass: Vec<f64>,
    transport_cost: f64,
    entropy: f64,
    regularized_objective: f64,
    maximum_constraint_violation: f64,
    constraint_status: String,
}
