//! Reading a portfolio from the six input csv files, and writing one to them.
//!
//! The expected files and columns are described in the README. Risk groups are added to the
//! portfolio sorted by their identifier and borrowers keep the order of `borrower.csv`, so the
//! same input and seed always give the same simulation result.

use csv::{Reader, Writer};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use serde::de::DeserializeOwned;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::path::Path;

use crate::borrower;
use crate::exposure;
use crate::portfolio::Portfolio;
use crate::risk_group;

/// Names of the input files within the input directory
pub const CORRELATION_FILE: &str = "correlation_matrix.csv";
pub const BORROWER_FILE: &str = "borrower.csv";
pub const RISK_FACTOR_FILE: &str = "risk_factors.csv";
pub const TRANSITION_FILE: &str = "transition_probabilities.csv";
pub const EXPOSURE_FILE: &str = "exposures.csv";
pub const VALUATION_FILE: &str = "valuations.csv";

#[derive(Debug, Deserialize, Serialize)]
struct CovarianceCell {
    risk_factor_1: usize,
    risk_factor_2: usize,
    correlation: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct BorrowerRow {
    borrower_id: String,
    risk_group: String,
    rating: usize,
    r2: f64,
    eps: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct MigrationProb {
    borrower_id: String,
    rating: usize,
    probability: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct RiskFactor {
    borrower_id: String,
    risk_factor: usize,
    weight: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct ExposureRow {
    exposure_id: String,
    borrower_id: String,
    #[allow(dead_code)]
    outstanding: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct Valuation {
    exposure_id: String,
    rating: usize,
    valuation: f64,
}

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn read_rows<T: DeserializeOwned>(path: &Path, file: &str) -> Result<Vec<T>> {
    let file_path = path.join(file);
    let mut rdr = Reader::from_path(&file_path).map_err(|e| format!("{}: {e}", file_path.display()))?;
    rdr.deserialize()
        .collect::<std::result::Result<Vec<T>, _>>()
        .map_err(|e| format!("{}: {e}", file_path.display()).into())
}

/// Set `entry[index] = value`, growing the vector with zeros if needed
fn set_indexed(entry: &mut Vec<f64>, index: usize, value: f64) {
    if entry.len() < index + 1 {
        entry.resize(index + 1, 0.);
    }
    entry[index] = value;
}

/// Read the correlation matrix from `correlation_matrix.csv`
pub fn read_correlation_matrix(path: &Path) -> Result<Array2<f64>> {
    let cells: Vec<CovarianceCell> = read_rows(path, CORRELATION_FILE)?;
    let n = cells.iter().map(|x| x.risk_factor_1.max(x.risk_factor_2)).max().ok_or("Empty correlation matrix")? + 1;
    let mut cov: Array2<f64> = Array2::zeros((n, n));
    for cell in cells {
        cov[[cell.risk_factor_1, cell.risk_factor_2]] = cell.correlation;
    }
    Ok(cov)
}

/// Read all input files from directory `path` and build the portfolio
pub fn read_portfolio(path: &Path) -> Result<Portfolio> {
    read_portfolio_with_ids(path).map(|(pf, _)| pf)
}

/// [`read_portfolio`] that also returns the borrower ids in portfolio order, i.e. in the order
/// of the per-borrower results of the simulation
pub fn read_portfolio_with_ids(path: &Path) -> Result<(Portfolio, Vec<String>)> {
    read_portfolio_with_names(path).map(|(pf, names)| (pf, names.borrowers))
}

/// Identifiers of the input files, in portfolio order
#[derive(Debug, Clone, PartialEq)]
pub struct Names {
    /// Id of every borrower
    pub borrowers: Vec<String>,
    /// Id of every risk group
    pub risk_groups: Vec<String>,
}

/// [`read_portfolio`] that also returns the ids of the borrowers and risk groups
pub fn read_portfolio_with_names(path: &Path) -> Result<(Portfolio, Names)> {
    let cov = read_correlation_matrix(path)?;
    let num_risk_factors = cov.ncols();

    // Borrowers grouped by risk group, sorted by risk group id for a reproducible order
    let mut risk_groups: BTreeMap<String, Vec<BorrowerRow>> = BTreeMap::new();
    for borr in read_rows::<BorrowerRow>(path, BORROWER_FILE)? {
        risk_groups.entry(borr.risk_group.clone()).or_default().push(borr);
    }

    let mut mig_probs: HashMap<String, Vec<f64>> = HashMap::new();
    for row in read_rows::<MigrationProb>(path, TRANSITION_FILE)? {
        set_indexed(mig_probs.entry(row.borrower_id).or_default(), row.rating, row.probability);
    }

    let mut risk_factors: HashMap<String, Vec<f64>> = HashMap::new();
    for row in read_rows::<RiskFactor>(path, RISK_FACTOR_FILE)? {
        if row.risk_factor >= num_risk_factors {
            return Err(format!("Risk factor {} of borrower {} exceeds correlation matrix", row.risk_factor, row.borrower_id).into());
        }
        risk_factors.entry(row.borrower_id).or_insert_with(|| vec![0.; num_risk_factors])[row.risk_factor] = row.weight;
    }

    // Exposures keep the order of the file
    let mut exposures: HashMap<String, Vec<ExposureRow>> = HashMap::new();
    for row in read_rows::<ExposureRow>(path, EXPOSURE_FILE)? {
        exposures.entry(row.borrower_id.clone()).or_default().push(row);
    }

    let mut valuations: HashMap<String, Vec<f64>> = HashMap::new();
    for row in read_rows::<Valuation>(path, VALUATION_FILE)? {
        set_indexed(valuations.entry(row.exposure_id).or_default(), row.rating, row.valuation);
    }

    let mut pf = Portfolio::new(cov);
    let mut names = Names { borrowers: Vec::new(), risk_groups: Vec::new() };
    for (group_id, borr_list) in risk_groups {
        let mut rg = risk_group::RiskGroup::new();

        for borr in borr_list {
            let id = &borr.borrower_id;
            let prob = mig_probs.remove(id).ok_or_else(|| format!("Transition probabilities of borrower {id} not found"))?;
            let rf = risk_factors.remove(id).ok_or_else(|| format!("Risk factors of borrower {id} not found"))?;
            let exp_list = exposures.remove(id).ok_or_else(|| format!("Exposures of borrower {id} not found"))?;

            let mut b = borrower::Borrower::new(rf, borr.rating, borr.r2, borr.eps, prob);
            for exp in exp_list {
                let val = valuations.remove(&exp.exposure_id).ok_or_else(|| format!("Valuations of exposure {} not found", exp.exposure_id))?;
                b.add_exposure(exposure::Exposure::new(val));
            }
            rg.add_borrower(b);
            names.borrowers.push(borr.borrower_id);
        }
        pf.add_risk_group(rg);
        names.risk_groups.push(group_id);
    }
    Ok((pf, names))
}

fn write_rows<T: Serialize>(path: &Path, file: &str, rows: impl IntoIterator<Item = T>) -> Result<()> {
    let file_path = path.join(file);
    let err = |e: csv::Error| format!("{}: {e}", file_path.display());
    let mut wtr = Writer::from_path(&file_path).map_err(err)?;
    for row in rows {
        wtr.serialize(row).map_err(err)?;
    }
    wtr.flush().map_err(|e| format!("{}: {e}", file_path.display()))?;
    Ok(())
}

/// Write a portfolio to the six input csv files in directory `path` (created if needed), so that
/// the binary can run on it. [`read_portfolio`] of the written files gives the same portfolio
/// (values are written with full precision) in the same order, so the simulation results are
/// identical.
///
/// Borrowers, risk groups and exposures are numbered in portfolio order with zero-padded ids
/// (`B0000001`, `RG000001`, `E00000001`). Only non-zero risk factor weights are written. The
/// column `outstanding` of `exposures.csv` is not used by the model and set to the valuation in
/// the current rating. Returns the borrower ids in portfolio order.
pub fn write_portfolio(pf: &Portfolio, path: &Path) -> Result<Vec<String>> {
    std::fs::create_dir_all(path).map_err(|e| format!("{}: {e}", path.display()))?;

    let cov = pf.cov();
    write_rows(path, CORRELATION_FILE, cov.indexed_iter().map(|((i, j), &c)| CovarianceCell {
        risk_factor_1: i,
        risk_factor_2: j,
        correlation: c,
    }))?;

    let (mut borrowers, mut factors, mut transitions, mut exposures, mut valuations) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ids = Vec::new();
    let mut num_exposures = 0;
    for (g, rg) in pf.iter_risk_group().enumerate() {
        let risk_group = format!("RG{:06}", g + 1);
        for borr in rg.iter_borrower() {
            let borrower_id = format!("B{:07}", ids.len() + 1);
            borrowers.push(BorrowerRow {
                borrower_id: borrower_id.clone(),
                risk_group: risk_group.clone(),
                rating: borr.rating(),
                r2: borr.rho(),
                eps: borr.eps(),
            });
            for (risk_factor, &weight) in borr.risk_factor_weights().iter().enumerate() {
                if weight != 0.0 {
                    factors.push(RiskFactor { borrower_id: borrower_id.clone(), risk_factor, weight });
                }
            }
            for (rating, &probability) in borr.migration_probabilities().iter().enumerate() {
                transitions.push(MigrationProb { borrower_id: borrower_id.clone(), rating, probability });
            }
            for exp in borr.exposures() {
                num_exposures += 1;
                let exposure_id = format!("E{num_exposures:08}");
                let val = exp.valuations();
                exposures.push(ExposureRow {
                    exposure_id: exposure_id.clone(),
                    borrower_id: borrower_id.clone(),
                    outstanding: val.get(borr.rating()).copied().unwrap_or(0.0),
                });
                for (rating, &valuation) in val.iter().enumerate() {
                    valuations.push(Valuation { exposure_id: exposure_id.clone(), rating, valuation });
                }
            }
            ids.push(borrower_id);
        }
    }
    write_rows(path, BORROWER_FILE, borrowers)?;
    write_rows(path, RISK_FACTOR_FILE, factors)?;
    write_rows(path, TRANSITION_FILE, transitions)?;
    write_rows(path, EXPOSURE_FILE, exposures)?;
    write_rows(path, VALUATION_FILE, valuations)?;
    Ok(ids)
}
