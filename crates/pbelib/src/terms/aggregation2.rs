//! Aggregation for two internal coordinates, by the extended fixed pivot method of Vale and `McKenna` (2005).

use std::fmt;
use std::sync::{Mutex, PoisonError};
use std::thread;

use super::pivots2::Pivots2;
use super::{OutOfDomain, Rates2, Validity, check_not_negative};
use crate::error::{Error, Result, check_len};
use crate::function::{Function, Pointwise};
use crate::grid2::Grid2;

/// Number of pairs of cells for which the frequency is evaluated at once, approximately. Their coordinates
/// for all pairs would need 4 times the memory of the frequencies.
const BLOCK: usize = 1 << 14;

/// Aggregation of particles with two internal coordinates.
///
/// Two particles `(x1, x2)` and `(x1', x2')` form a particle with the volumes `x1^m1 + x1'^m1` and
/// `x2^m2 + x2'^m2`. The conserved moments `m1` and `m2` are 1 (default) if the coordinates are amounts, such
/// as the masses of two components. For `m1 = m2 = 1`, the rate of change of the number density `u` is
///
/// ```text
/// du/dt = 1/2 ∫(0,x1) ∫(0,x2) a(x1-x1', x2-x2', x1', x2') u(x1-x1', x2-x2') u(x1', x2') dx2' dx1'
///         - u(x1, x2) ∫(0,∞) ∫(0,∞) a(x1, x2, x1', x2') u(x1', x2') dx2' dx1'
/// ```
///
/// The aggregation frequency `a(x1, x2, x1', x2', t, y)` must be symmetric: exchanging both particles does not
/// change it. It is evaluated only for one of both orders. Negative values are taken as 0, or are an error
/// if the function is [`Invariant`](crate::function::Invariant).
///
/// # Method
///
/// The particles of each cell are taken to be at its [pivot](Grid2::pivots_at_start). A new particle
/// between four pivots is distributed over them, such that the number of particles, both volumes and their
/// product are conserved ([Vale & McKenna, 2005](https://doi.org/10.1021/ie050179s)).
///
/// Between the last pivots and the end of the grid, a particle is replaced by a larger number of particles
/// with the same composition, as large as the last pivots allow. Both volumes are conserved, but not the
/// number. [`OutOfDomain`] defines what happens beyond the end of the grid, if one of the
/// coordinates is larger than it; [`OutOfDomain::Move`] does the same as before the end.
///
/// If both coordinates have a pivot at 0, particles of the first cell have no mass. They do not aggregate, and
/// the frequency is not evaluated for them.
///
/// The method overestimates the number of large particles if the grid is coarse. The time for one
/// evaluation and the memory are proportional to the square of the number of cells: a grid with 40x40 cells
/// needs 10 MB, and one with 100x100 cells 400 MB. It is up to 5 times more if one coordinate has only a few
/// cells.
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, Grid2, terms::Aggregation2};
///
/// let axis = Grid1::geometric(0.0, 50.0, 1.3, 20)?;
/// let grid = Grid2::new(axis.clone(), axis);
/// let u = grid.cell_averages(|x1, x2| (-x1 - x2).exp())?;
///
/// // Frequency proportional to the total mass and to a variable of the environment
/// let mut term = Aggregation2::new(|x1, x2, xp1, xp2, _t, y| y[0] * (x1 + x2 + xp1 + xp2)).on(&grid)?;
/// let rates = term.rates(0.0, &u, &[2.0])?;
///
/// // The mass of both components is conserved
/// for orders in [[1.0, 0.0], [0.0, 1.0]] {
///     let (birth, death) = (grid.moment(rates.birth, orders)?, grid.moment(rates.death, orders)?);
///     assert!((birth / death - 1.0).abs() < 1e-12);
/// }
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Aggregation2 {
    frequency: Box<dyn Function<4>>,
    moments: [f64; 2],
    out_of_domain: OutOfDomain,
}

impl Aggregation2 {
    /// Define aggregation with a closure for the frequency, `a(x1, x2, x1', x2', t, y)`.
    #[must_use]
    pub fn new(
        frequency: impl Fn(f64, f64, f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self::from_kernel(Pointwise(frequency))
    }

    /// Define aggregation with one of the [`kernels`](crate::kernels) for two coordinates, such as
    /// [`total`](crate::kernels::total), or with any other [`Function`].
    #[must_use]
    pub fn from_kernel(frequency: impl Function<4> + 'static) -> Self {
        Self {
            frequency: Box::new(frequency),
            moments: [1.0, 1.0],
            out_of_domain: OutOfDomain::default(),
        }
    }

    /// Set the conserved moment of each coordinate (default: 1 for both). They can be fractional.
    #[must_use]
    pub fn moments(mut self, moments: [f64; 2]) -> Self {
        self.moments = moments;
        self
    }

    /// Set what happens to particles larger than the grid (default: they are discarded).
    #[must_use]
    pub fn out_of_domain(mut self, rule: OutOfDomain) -> Self {
        self.out_of_domain = rule;
        self
    }

    pub(crate) fn conserved_moments(&self) -> [f64; 2] {
        self.moments
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the grid has negative values, if a moment is not finite and positive, if there is not enough
    /// memory, or if the frequency is [`Invariant`](crate::function::Invariant) and not valid.
    pub fn on(self, grid: &Grid2) -> Result<AggregationTerm2> {
        AggregationTerm2::new(self, grid)
    }
}

impl fmt::Debug for Aggregation2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Aggregation2")
            .field("moments", &self.moments)
            .field("out_of_domain", &self.out_of_domain)
            .finish_non_exhaustive()
    }
}

/// Aggregation on a given grid with two internal coordinates. Created by [`Aggregation2::on`].
pub struct AggregationTerm2 {
    frequency: Box<dyn Function<4>>,
    grid: Grid2,
    pivots: Pivots2,
    pairs: Pairs,
    sums: [Sums; 2],
    /// Frequency of each pair of cells in the order of `pairs`, for the time and environment of
    /// `validity`. For equal cells it is divided by 2, not to count the events twice.
    values: Vec<f64>,
    validity: Validity,
    numbers: Vec<f64>,
    parts: Vec<Part>,
    threads: usize,
    /// Birth in each cell, with an additional row and column that are not used.
    births: Vec<f64>,
    birth: Vec<f64>,
    death: Vec<f64>,
}

impl AggregationTerm2 {
    fn new(definition: Aggregation2, grid: &Grid2) -> Result<Self> {
        let n = grid.ncells();
        let [n1, n2] = grid.shape();
        let pivots = Pivots2::new(grid, definition.moments, definition.out_of_domain)?;
        let pairs = Pairs {
            shape: [n1, n2],
            skip_first: pivots.has_empty_corner(),
        };
        let no_memory = || {
            Error::invalid(
                "grid",
                format!("not enough memory for aggregation between all pairs of {n} cells"),
            )
        };
        let values = pairs.zeros().ok_or_else(no_memory)?;
        let sums = [
            Sums::new(&pivots, 0).ok_or_else(no_memory)?,
            Sums::new(&pivots, 1).ok_or_else(no_memory)?,
        ];
        let mut term = Self {
            parts: pairs.parts(values.len()).ok_or_else(no_memory)?,
            threads: 1,
            validity: Validity::new(definition.frequency.is_invariant()),
            frequency: definition.frequency,
            grid: grid.clone(),
            sums,
            pivots,
            pairs,
            values,
            numbers: vec![0.0; n],
            births: vec![0.0; (n1 + 1) * (n2 + 1)],
            birth: vec![0.0; n],
            death: vec![0.0; n],
        };
        if term.frequency.is_invariant() {
            // Errors can be found now, and the values are kept
            term.update_values(0.0, &[])?;
        }
        Ok(term)
    }

    /// Set the number of threads for the sum over all pairs of cells, at least 1.
    pub(crate) fn set_threads(&mut self, threads: usize) {
        self.threads = threads;
    }

    /// Compute the rates of birth and death.
    ///
    /// The frequency is evaluated only if `t` or `y` is not the same as in the last call.
    ///
    /// # Arguments
    ///
    /// - `t`: time.
    /// - `u`: cell averages of the number density.
    /// - `y`: environment variables.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells, or if the frequency fails or is not finite.
    pub fn rates(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<Rates2<'_>> {
        check_len("u", u, self.grid.ncells())?;
        self.update_values(t, y)?;

        let [n1, n2] = self.pairs.shape;
        for ((number, u), area) in self.numbers.iter_mut().zip(u).zip(self.grid.areas()) {
            *number = u * area;
        }
        add_pairs(
            Shared {
                pivots: &self.pivots,
                pairs: self.pairs,
                sums: &self.sums,
                values: &self.values,
                numbers: &self.numbers,
            },
            &mut self.parts,
            self.threads,
        );
        // Always in the same order, so that the result does not depend on the number of threads
        self.births.fill(0.0);
        self.death.fill(0.0);
        let mut loss = [0.0; 2];
        for part in &self.parts {
            add(&mut self.births, &part.births);
            add(&mut self.death, &part.death);
            add(&mut loss, &part.loss);
        }

        let births = self
            .births
            .chunks(n2 + 1)
            .take(n1)
            .flat_map(|row| &row[..n2]);
        for (((birth, sum), death), area) in self
            .birth
            .iter_mut()
            .zip(births)
            .zip(&mut self.death)
            .zip(self.grid.areas())
        {
            *birth = sum / area;
            *death /= area;
        }
        Ok(Rates2 {
            birth: &self.birth,
            death: &self.death,
            loss,
        })
    }

    /// Give all derivatives of the net rates to `add(row, column, value)`, where `column` is the index of
    /// `u`, and `row` that of the rate of change. The two rows after the cells are the losses of both volumes.
    /// Values for the same position have to be added.
    pub(crate) fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        mut add: impl FnMut(usize, usize, f64),
    ) -> Result<()> {
        let n = self.grid.ncells();
        check_len("u", u, n)?;
        self.update_values(t, y)?;
        let (n2, areas) = (self.pairs.shape[1], self.grid.areas());
        let mut values = self.values.iter();
        for row in self.pairs.rows() {
            for (jp, value) in (row.start..n2).zip(&mut values) {
                let (p, q) = (row.i * n2 + row.j, row.ip * n2 + jp);
                let volumes = row.volumes(&self.pivots, jp);
                let target = self.pivots.assign(volumes);
                // Derivatives of the number of events, which is proportional to u[p] u[q]
                let factor = value * areas[p] * areas[q];
                for (column, events) in [(p, factor * u[q]), (q, factor * u[p])] {
                    for cell in [p, q] {
                        add(cell, column, -events / areas[cell]);
                    }
                    let Some(target) = target else {
                        add(n, column, volumes[0] * events);
                        add(n + 1, column, volumes[1] * events);
                        continue;
                    };
                    for (a, weights) in target.weights.iter().enumerate() {
                        for (b, weight) in weights.iter().enumerate() {
                            // Cells that do not exist have a weight of 0
                            if *weight > 0.0 {
                                let cell = (target.lower[0] + a) * n2 + target.lower[1] + b;
                                add(cell, column, weight * events / areas[cell]);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Derivatives of the rate of death in each cell with respect to `u` of the same cell. This is an
    /// approximation of the negative Jacobian that keeps the matrix sparse.
    pub(crate) fn death_derivatives(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<Vec<f64>> {
        check_len("u", u, self.grid.ncells())?;
        self.update_values(t, y)?;
        let (n2, areas) = (self.pairs.shape[1], self.grid.areas());
        let mut derivatives = vec![0.0; u.len()];
        let mut values = self.values.as_slice();
        for Row { i, j, ip, start } in self.pairs.rows() {
            let (row_values, rest) = values.split_at(n2 - start);
            values = rest;
            let p = i * n2 + j;
            let mut sum = 0.0;
            for (value, q) in row_values.iter().zip(ip * n2 + start..) {
                // For equal cells, the value is a half, but the rate is proportional to the square of u[p]
                let value = if p == q { 2.0 * value } else { *value };
                sum += value * u[q] * areas[q];
                derivatives[q] += value * u[p] * areas[p];
            }
            derivatives[p] += sum;
        }
        Ok(derivatives)
    }

    fn update_values(&mut self, t: f64, y: &[f64]) -> Result<()> {
        let n2 = self.pairs.shape[1];
        let [x1, x2] = self.grid.pivots();
        self.validity.update(t, y, || {
            let mut x: [Vec<f64>; 4] = [const { Vec::new() }; 4];
            let mut rest = self.values.as_mut_slice();
            let mut rows = self.pairs.rows().peekable();
            while let Some(Row { i, j, ip, start }) = rows.next() {
                let n = x[0].len() + n2 - start;
                x[0].resize(n, x1[i]);
                x[1].resize(n, x2[j]);
                x[2].resize(n, x1[ip]);
                x[3].extend_from_slice(&x2[start..]);
                if n >= BLOCK || rows.peek().is_none() {
                    let (values, after) = std::mem::take(&mut rest).split_at_mut(n);
                    rest = after;
                    self.frequency
                        .evaluate(x.each_ref().map(Vec::as_slice), t, y, values)?;
                    x.iter_mut().for_each(Vec::clear);
                }
            }
            let invariant = self.frequency.is_invariant();
            check_not_negative("aggregation frequency", &mut self.values, invariant)?;
            let mut first = 0;
            for Row { i, j, ip, start } in self.pairs.rows() {
                if i == ip && j == start {
                    self.values[first] /= 2.0;
                }
                first += n2 - start;
            }
            Ok(())
        })
    }
}

impl fmt::Debug for AggregationTerm2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AggregationTerm2")
            .field("shape", &self.pairs.shape)
            .finish_non_exhaustive()
    }
}

/// Largest number of parts of the sum over all pairs of cells.
const PARTS: usize = 32;

/// Smallest number of pairs of cells in a part, except the last one. Smaller parts would need more time to
/// add their results.
const PART_SIZE: usize = 4096;

/// A part of the sum over all pairs of cells, and its results. The division does not depend on the number of
/// threads.
struct Part {
    /// First cells `(i, ip)` of the first coordinate for the pairs of this part, and how many follow.
    start: (usize, usize),
    ngroups: usize,
    /// Index of the frequency of the first pair.
    first: usize,
    /// Birth in each cell, with an additional row and column that are not used.
    births: Vec<f64>,
    death: Vec<f64>,
    loss: [f64; 2],
}

/// What is needed to compute any part.
#[derive(Clone, Copy)]
struct Shared<'a> {
    pivots: &'a Pivots2,
    pairs: Pairs,
    sums: &'a [Sums; 2],
    values: &'a [f64],
    numbers: &'a [f64],
}

impl Shared<'_> {
    /// Number of particles that are formed and disappear by aggregation of the pairs of one part.
    fn compute(&self, part: &mut Part) {
        part.births.fill(0.0);
        part.death.fill(0.0);
        part.loss = [0.0; 2];
        let (n2, numbers) = (self.pairs.shape[1], self.numbers);
        // Birth for a given sum of `x1`, for all values of `x2`
        let mut line = vec![0.0; n2 + 1];
        let mut rows = self.pairs.rows_of(part.start, part.ngroups).peekable();
        let mut values = &self.values[part.first..];
        while let Some(&Row { i, ip, .. }) = rows.peek() {
            line.fill(0.0);
            let sum1 = self.sums[0].get(i, ip);
            while let Some(row) = rows.next_if(|row| (row.i, row.ip) == (i, ip)) {
                let Row { j, start, .. } = row;
                let (row_values, rest) = values.split_at(n2 - start);
                values = rest;
                let cell = i * n2 + j;
                let number = numbers[cell];
                if number == 0.0 {
                    continue;
                }
                let others = ip * n2 + start..(ip + 1) * n2;
                let others_numbers = &numbers[others.clone()];
                let deaths = &mut part.death[others];
                let sums2 = &self.sums[1].row(j)[start..];
                // Both sums are between pivots
                let simple = match sum1 {
                    Some(_) => self.sums[1].nbetween[j].saturating_sub(start),
                    None => 0,
                };
                let mut death = 0.0;
                for (((value, number_p), death_p), sum2) in row_values
                    .iter()
                    .zip(others_numbers)
                    .zip(&mut *deaths)
                    .zip(sums2)
                    .take(simple)
                {
                    let events = value * number * number_p;
                    death += events;
                    *death_p += events;
                    line[sum2.lower] += sum2.weight * events;
                    line[sum2.lower + 1] += (1.0 - sum2.weight) * events;
                }
                for k in simple..row_values.len() {
                    let events = row_values[k] * number * others_numbers[k];
                    if events == 0.0 {
                        continue;
                    }
                    death += events;
                    deaths[k] += events;
                    let volumes = row.volumes(self.pivots, start + k);
                    if let Some(target) = self.pivots.assign(volumes) {
                        let first = target.lower[0] * (n2 + 1) + target.lower[1];
                        for (first, weights) in
                            [first, first + n2 + 1].into_iter().zip(target.weights)
                        {
                            part.births[first] += weights[0] * events;
                            part.births[first + 1] += weights[1] * events;
                        }
                    } else {
                        part.loss[0] += volumes[0] * events;
                        part.loss[1] += volumes[1] * events;
                    }
                }
                part.death[cell] += death;
            }
            if let Some(sum1) = sum1 {
                let births = part.births[sum1.lower * (n2 + 1)..].chunks_mut(n2 + 1);
                for (births, weight) in births.zip([sum1.weight, 1.0 - sum1.weight]) {
                    for (birth, line) in births.iter_mut().zip(&line) {
                        *birth += weight * line;
                    }
                }
            }
        }
    }
}

/// Compute all parts with a number of threads, including the current one.
fn add_pairs(shared: Shared, parts: &mut [Part], threads: usize) {
    let threads = threads.min(parts.len());
    if threads <= 1 {
        for part in parts {
            shared.compute(part);
        }
        return;
    }
    // Each thread takes the next part when it is ready. A thread only holds the lock to take a part, which
    // cannot panic
    let queue = Mutex::new(parts.iter_mut());
    let work = || {
        loop {
            let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some(part) = next else { break };
            shared.compute(part);
        }
    };
    thread::scope(|scope| {
        for _ in 1..threads {
            // If the system cannot create more threads, the others do all the work
            if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                break;
            }
        }
        work();
    });
}

fn add(sum: &mut [f64], values: &[f64]) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += value;
    }
}

/// All pairs of cells `(i, j)` and `(ip, jp)`, each of them once. Pairs with the same `i` and `ip` are
/// together, because their sums of `x1` are the same.
#[derive(Clone, Copy, Debug)]
struct Pairs {
    shape: [usize; 2],
    /// Whether the first cell is not part of any pair.
    skip_first: bool,
}

/// Pairs of the cell `(i, j)` with the cells `(ip, start)`, `(ip, start + 1)`, ... until the end of the row.
#[derive(Clone, Copy, Debug)]
struct Row {
    i: usize,
    j: usize,
    ip: usize,
    start: usize,
}

impl Row {
    /// Volumes of the particle that is formed.
    fn volumes(&self, pivots: &Pivots2, jp: usize) -> [f64; 2] {
        let [v1, v2] = pivots.axes.each_ref().map(|axis| &axis.volumes);
        [v1[self.i] + v1[self.ip], v2[self.j] + v2[jp]]
    }
}

impl Pairs {
    /// A zero for each pair, or nothing if there is not enough memory.
    fn zeros(self) -> Option<Vec<f64>> {
        let n = self.shape[0].checked_mul(self.shape[1])? - usize::from(self.skip_first);
        let npairs = n.checked_mul(n + 1)? / 2;
        zeros(npairs)
    }

    /// Cells `(i, ip)` of the first coordinate, from the given ones.
    fn groups(self, start: (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
        let n1 = self.shape[0];
        (start.0..n1).flat_map(move |i| {
            let first = if i == start.0 { start.1 } else { i };
            (first..n1).map(move |ip| (i, ip))
        })
    }

    fn rows(self) -> impl Iterator<Item = Row> {
        self.groups((0, 0)).flat_map(move |group| self.group(group))
    }

    fn rows_of(self, start: (usize, usize), ngroups: usize) -> impl Iterator<Item = Row> {
        let groups = self.groups(start).take(ngroups);
        groups.flat_map(move |group| self.group(group))
    }

    fn group(self, (i, ip): (usize, usize)) -> impl Iterator<Item = Row> {
        let first = usize::from(i == 0 && self.skip_first);
        (first..self.shape[1]).map(move |j| Row {
            i,
            j,
            ip,
            start: if i == ip { j } else { 0 },
        })
    }

    /// Divide all pairs into parts of similar size. `None` if there is not enough memory.
    fn parts(self, npairs: usize) -> Option<Vec<Part>> {
        let [n1, n2] = self.shape;
        let size = npairs.div_ceil(PARTS).max(PART_SIZE);
        let (mut parts, mut first): (Vec<Part>, usize) = (Vec::new(), 0);
        for group in self.groups((0, 0)) {
            // A new part begins when the pairs before this group fill the others
            if first >= parts.len() * size {
                parts.push(Part {
                    start: group,
                    ngroups: 0,
                    first,
                    births: zeros((n1 + 1) * (n2 + 1))?,
                    death: zeros(n1 * n2)?,
                    loss: [0.0; 2],
                });
            }
            parts.last_mut()?.ngroups += 1;
            first += self.group(group).map(|row| n2 - row.start).sum::<usize>();
        }
        Some(parts)
    }
}

/// A vector of zeros, or nothing if there is not enough memory.
fn zeros(n: usize) -> Option<Vec<f64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(n).ok()?;
    values.resize(n, 0.0);
    Some(values)
}

/// Position between two pivots of one coordinate.
#[derive(Clone, Copy, Debug)]
struct Between {
    lower: usize,
    /// Number of particles for the lower pivot; the next one receives the rest.
    weight: f64,
}

/// Sums of the volumes of all pairs of pivots of one coordinate.
struct Sums {
    /// Position of each sum. It is only valid if the sum is not above the last pivot.
    positions: Vec<Between>,
    /// Number of pivots that can be added to each pivot without passing the last one.
    nbetween: Vec<usize>,
}

impl Sums {
    /// Nothing if there is not enough memory.
    fn new(pivots: &Pivots2, axis: usize) -> Option<Self> {
        let pivots = &pivots.axes[axis];
        let (volumes, last) = (&pivots.volumes, pivots.volumes[pivots.volumes.len() - 1]);
        let (mut positions, mut nbetween) = (vec![], vec![]);
        // For a grid with few cells in the other coordinate, this is more than the frequencies
        positions
            .try_reserve_exact(volumes.len().checked_mul(volumes.len())?)
            .ok()?;
        for a in volumes {
            nbetween.push(volumes.partition_point(|b| a + b <= last));
            positions.extend(volumes.iter().map(|b| {
                let target = pivots.assign(a + b);
                Between {
                    lower: target.lower,
                    weight: target.weights[0],
                }
            }));
        }
        Some(Self {
            positions,
            nbetween,
        })
    }

    fn row(&self, i: usize) -> &[Between] {
        let n = self.nbetween.len();
        &self.positions[i * n..(i + 1) * n]
    }

    /// Position of a sum, if it is not above the last pivot.
    fn get(&self, i: usize, ip: usize) -> Option<Between> {
        (ip < self.nbetween[i]).then(|| self.row(i)[ip])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Grid1, kernels};

    fn grid(at_start: [bool; 2]) -> Grid2 {
        Grid2::new(
            Grid1::geometric(0.0, 5.0, 1.5, 5).unwrap(),
            Grid1::linear(0.0, 3.0, 4).unwrap(),
        )
        .pivots_at_start(at_start)
        .unwrap()
    }

    /// The rates are quadratic in `u`, so central differences are exact.
    #[test]
    fn derivatives() {
        for (at_start, rule) in [
            ([false, false], OutOfDomain::Discard),
            ([false, false], OutOfDomain::Move),
            ([true, true], OutOfDomain::Discard),
            ([true, false], OutOfDomain::Move),
        ] {
            let grid = grid(at_start);
            let n = grid.ncells();
            let mut term =
                Aggregation2::new(|x1, x2, xp1, xp2, t, y| t + y[0] * (x1 + xp1) + x2 * xp2)
                    .out_of_domain(rule)
                    .on(&grid)
                    .unwrap();
            let (t, y) = (0.5, [2.0]);
            let u: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64).sin()).collect();

            let mut jacobian = vec![0.0; (n + 2) * n];
            term.add_jacobian(t, &u, &y, |i, j, value| jacobian[i * n + j] += value)
                .unwrap();
            let death_derivatives = term.death_derivatives(t, &u, &y).unwrap();
            for j in 0..n {
                let mut shifted = |h: f64| {
                    let mut u = u.clone();
                    u[j] += h;
                    let rates = term.rates(t, &u, &y).unwrap();
                    let net = rates.birth.iter().zip(rates.death).map(|(b, d)| b - d);
                    let values: Vec<f64> = net.chain(rates.loss).collect();
                    (values, rates.death[j])
                };
                let ((after, death_after), (before, death_before)) = (shifted(0.5), shifted(-0.5));
                for i in 0..n + 2 {
                    let (exact, expected) = (jacobian[i * n + j], after[i] - before[i]);
                    assert!(
                        (exact - expected).abs() < 1e-11,
                        "{i} {j}: {exact} != {expected}"
                    );
                }
                let (exact, expected) = (death_derivatives[j], death_after - death_before);
                assert!(
                    (exact - expected).abs() < 1e-11,
                    "{j}: {exact} != {expected}"
                );
            }
        }
    }

    /// The function is called for blocks of pairs, and each pair of cells is there once.
    #[test]
    fn blocks() {
        struct Recorder(std::sync::mpsc::SyncSender<[Vec<f64>; 4]>);
        impl Function<4> for Recorder {
            fn evaluate(&self, x: [&[f64]; 4], _: f64, _: &[f64], out: &mut [f64]) -> Result<()> {
                out.fill(1.0);
                self.0.send(x.map(<[f64]>::to_vec)).unwrap();
                Ok(())
            }
        }
        let axis = Grid1::linear(0.0, 1.0, 16).unwrap();
        let grid = Grid2::new(axis.clone(), axis)
            .pivots_at_start([true, true])
            .unwrap();
        let (sender, receiver) = std::sync::mpsc::sync_channel(10);
        let mut term = Aggregation2::from_kernel(Recorder(sender))
            .on(&grid)
            .unwrap();
        term.rates(0.0, &vec![0.0; 256], &[]).unwrap();

        let calls: Vec<_> = receiver.try_iter().collect();
        assert_eq!(calls.len(), 2);
        let mut pairs = vec![];
        for x in &calls {
            assert!(x[0].len() < BLOCK + 16 && x.iter().all(|values| values.len() == x[0].len()));
            for i in 0..x[0].len() {
                let (mut p, mut q) = ([x[0][i], x[1][i]], [x[2][i], x[3][i]]);
                assert!(p[0] + p[1] > 0.0 && q[0] + q[1] > 0.0);
                if p > q {
                    (p, q) = (q, p);
                }
                pairs.push([p, q]);
            }
        }
        pairs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        pairs.dedup();
        assert_eq!(pairs.len(), 255 * 256 / 2);
    }

    /// All parts together have all pairs, and the result has the same bits for any number of threads.
    #[test]
    fn threads() {
        let axis = |n| Grid1::geometric(0.0, 5.0, 1.2, n).unwrap();
        for (shape, at_start) in [
            ([20, 15], [true, true]),
            ([1, 7], [false; 2]),
            ([9, 1], [false; 2]),
        ] {
            let grid = Grid2::new(axis(shape[0]), axis(shape[1]))
                .pivots_at_start(at_start)
                .unwrap();
            let u = grid.cell_averages(|x1, x2| (-x1 - 2.0 * x2).exp()).unwrap();
            let mut term = Aggregation2::from_kernel(kernels::total(kernels::sum(1.0)))
                .on(&grid)
                .unwrap();
            assert!(term.parts.len() <= PARTS);
            let groups: Vec<_> = (term.parts.iter())
                .flat_map(|part| term.pairs.groups(part.start).take(part.ngroups))
                .collect();
            assert_eq!(groups, term.pairs.groups((0, 0)).collect::<Vec<_>>());
            let mut results = vec![];
            for threads in [1, 2, 5, 1000] {
                term.set_threads(threads);
                let rates = term.rates(0.0, &u, &[]).unwrap();
                results.push((rates.birth.to_vec(), rates.death.to_vec(), rates.loss));
            }
            assert!(results.iter().all(|result| *result == results[0]));
        }
    }

    #[test]
    fn too_many_cells() {
        for n in [1 << 20, usize::MAX / 2] {
            let pairs = Pairs {
                shape: [n, n],
                skip_first: false,
            };
            assert!(pairs.zeros().is_none());
        }
        // A grid with 1e7 cells is possible, but not aggregation
        let axis = |n| Grid1::linear(0.0, 1.0, n).unwrap();
        let grid = Grid2::new(axis(10_000), axis(1_000));
        let term = Aggregation2::from_kernel(kernels::total(kernels::constant(1.0))).on(&grid);
        assert!(matches!(
            term,
            Err(Error::InvalidArgument { name: "grid", .. })
        ));
    }

    /// The table of one coordinate can need more memory than the frequencies.
    #[test]
    fn too_many_cells_of_one_coordinate() {
        let axis = |n| Grid1::linear(0.0, 1.0, n).unwrap();
        let grid = Grid2::new(axis(5_000_000), axis(1));
        let pivots = Pivots2::new(&grid, [1.0, 1.0], OutOfDomain::Discard).unwrap();
        assert!(Sums::new(&pivots, 0).is_none());
        assert!(Sums::new(&pivots, 1).is_some());
    }
}
