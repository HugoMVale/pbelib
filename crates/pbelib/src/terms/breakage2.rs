//! Breakage for two internal coordinates, by the extended fixed pivot method of Vale and `McKenna` (2005).

use std::fmt;

use super::breakage::{
    Daughters, Kind, POINTS, VOLUME_TOLERANCE, check_discrete, limits, points, remove_negative,
};
use super::pivots2::{Pivots2, Target2};
use super::{OutOfDomain, Rates2, Target, Validity, check_not_negative};
use crate::error::{Error, Result, check_len};
use crate::function::{Function, Invariant, Pointwise};
use crate::grid2::Grid2;
use crate::quadrature::GaussLegendre;

/// Largest difference from 1 of the sums for [`Daughters2::discrete`].
const DISCRETE_TOLERANCE: f64 = 1e-9;

/// Breakage of particles with two internal coordinates.
///
/// The rate of change of the number density `u` is
///
/// ```text
/// du/dt = ∫(x1,∞) ∫(x2,∞) d(x1, x2, x1', x2') b(x1', x2') u(x1', x2') dx2' dx1' - b(x1, x2) u(x1, x2)
/// ```
///
/// where `b(x1, x2, t, y)` is the breakage frequency, and `d(x1, x2, x1', x2', t, y)` is the number density of
/// the fragments `(x1, x2)` of a particle `(x1', x2')`, see [`Daughters2`]. Breakage conserves the moments `m1`
/// of `x1` and `m2` of `x2`, which are 1 (default) if the coordinates are amounts, such as the masses of two
/// components. Negative values of the frequency are taken as 0, or are an error if the function is
/// [`Invariant`].
///
/// # Method
///
/// The particles of each cell are taken to be at its [pivot](Grid2::pivots_at_start). A fragment between
/// four pivots is distributed over them, such that the number of particles, both volumes `x1^m1` and `x2^m2`,
/// and their product are conserved ([Vale & McKenna, 2005](https://doi.org/10.1021/ie050179s)).
///
/// Fragments between the start of the grid and the first pivot of a coordinate are replaced by particles with
/// their average composition at this pivot. Both volumes are conserved, but not the number. If a fragment has
/// little of one component and much of the other, these particles can be larger than the original one. If they
/// would be above the last pivot, as for pure fragments, the fragments leave the domain, also with
/// [`OutOfDomain::Move`]; see [`Rates2::loss`]. For two components, use pivots at 0, which avoid all this.
/// [`OutOfDomain`] defines what happens to fragments smaller than the grid; [`OutOfDomain::Move`] does the same
/// as above the start.
///
/// If both coordinates have a pivot at 0, particles of the first cell have no mass. They do not break, and the
/// frequency is not evaluated for them. Fragments next to this pivot are replaced by pure particles of both
/// components.
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, Grid2, terms::{Breakage2, Daughters, Daughters2}};
///
/// let axis = Grid1::geometric(0.0, 50.0, 1.3, 20)?;
/// let grid = Grid2::new(axis.clone(), axis);
/// let u = grid.cell_averages(|x1, x2| (-x1 - x2).exp())?;
///
/// // Two fragments with the composition of the particle
/// let daughters = Daughters2::same_composition(Daughters::uniform());
/// let mut term = Breakage2::new(|x1, x2, _t, y| y[0] * (x1 + x2), daughters).on(&grid)?;
/// let rates = term.rates(0.0, &u, &[2.0])?;
///
/// // The mass of both components is conserved
/// for orders in [[1.0, 0.0], [0.0, 1.0]] {
///     let (birth, death) = (grid.moment(rates.birth, orders)?, grid.moment(rates.death, orders)?);
///     assert!((birth / death - 1.0).abs() < 1e-12);
/// }
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Breakage2 {
    frequency: Box<dyn Function<2>>,
    daughters: Daughters2,
    moments: [f64; 2],
    out_of_domain: OutOfDomain,
}

impl Breakage2 {
    /// Define breakage with a closure for the frequency, `b(x1, x2, t, y)`.
    #[must_use]
    pub fn new(
        frequency: impl Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
        daughters: Daughters2,
    ) -> Self {
        Self::from_function(Pointwise(frequency), daughters)
    }

    /// Define breakage with any [`Function`] for the frequency.
    #[must_use]
    pub fn from_function(frequency: impl Function<2> + 'static, daughters: Daughters2) -> Self {
        Self {
            frequency: Box::new(frequency),
            daughters,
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

    /// Set what happens to fragments smaller than the grid (default: they are discarded).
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
    /// If the grid has negative values, if a moment is not finite and positive, if there is not enough memory,
    /// or if the [`Daughters2`] are not valid. The latter can only be checked here if they do not depend
    /// on `t` or `y`, see [`Daughters2::invariant`].
    pub fn on(self, grid: &Grid2) -> Result<BreakageTerm2> {
        BreakageTerm2::new(self, grid)
    }
}

impl fmt::Debug for Breakage2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Breakage2")
            .field("daughters", &self.daughters)
            .field("moments", &self.moments)
            .field("out_of_domain", &self.out_of_domain)
            .finish_non_exhaustive()
    }
}

/// Fragments formed when a particle with two internal coordinates breaks.
///
/// Here, the volumes of a particle are both conserved quantities, `x1^m1` and `x2^m2`. The fragments must have
/// both volumes of the original particle.
///
/// # Examples
///
/// ```
/// use pbelib::terms::{Daughters, Daughters2};
///
/// // Two equal fragments with the composition of the particle
/// let equal = Daughters2::same_composition(Daughters::equal(2));
/// // The components separate
/// let separation = Daughters2::discrete([(1.0, 0.0, 1.0), (0.0, 1.0, 1.0)]);
/// // Two fragments with random and independent amounts of both components
/// let random = Daughters2::invariant(|_x1, _x2, xp1, xp2| 2.0 / (xp1 * xp2));
/// ```
pub struct Daughters2(Kind2);

enum Kind2 {
    Function(Box<dyn Function<4>>),
    SameComposition(Daughters),
    Discrete(Vec<(f64, f64, f64)>),
}

impl Daughters2 {
    /// Fragments with the composition of the original particle: each of them has the same fraction `z` of both
    /// volumes. Any [`Daughters`] that are defined by this fraction can be used:
    /// [`uniform`](Daughters::uniform), [`equal`](Daughters::equal), [`discrete`](Daughters::discrete) and
    /// [`self_similar`](Daughters::self_similar).
    #[must_use]
    pub fn same_composition(daughters: Daughters) -> Self {
        Self(Kind2::SameComposition(daughters))
    }

    /// Given fragments `(z1, z2, number)`, where `z1` and `z2` are the fractions of both volumes of the original
    /// particle, between 0 and 1. The sums of `z1 * number` and of `z2 * number` must be 1. Fragments without
    /// any volume, for example those with `z1 = 0` of a particle with `x2 = 0`, are ignored.
    #[must_use]
    pub fn discrete(fragments: impl IntoIterator<Item = (f64, f64, f64)>) -> Self {
        Self(Kind2::Discrete(fragments.into_iter().collect()))
    }

    /// Continuous distribution given by a closure `d(x1, x2, x1', x2')`, the number density of the fragments
    /// `(x1, x2)` of a particle `(x1', x2')`. It is only evaluated for `0 < x1 < x1'` and `0 < x2 < x2'`, and only
    /// once. This is the most general definition, but it needs many evaluations: about 17 million for
    /// a grid with 40x40 cells.
    ///
    /// The fragments must have both volumes of the original particle:
    ///
    /// ```text
    /// ∫(0,x1') ∫(0,x2') x1^m1 d(x1, x2, x1', x2') dx2 dx1 = x1'^m1
    /// ∫(0,x1') ∫(0,x2') x2^m2 d(x1, x2, x1', x2') dx2 dx1 = x2'^m2
    /// ```
    ///
    /// Differences up to 5%, due to the numerical integration, are corrected. Larger ones are an error, which
    /// means that the distribution is wrong, too narrow, or infinite at 0. Negative values are an error too, except for
    /// rounding. A density cannot describe the fragments of pure particles, which are at a pivot at 0,
    /// so it is an error if they break.
    ///
    /// This is checked when the term is prepared for a grid, if the breakage frequency is [`Invariant`] too.
    /// Otherwise, it is checked when the rates are computed, because the fragments of particles with
    /// frequency 0 are not checked.
    #[must_use]
    pub fn invariant(
        distribution: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self::from_function(Invariant(distribution))
    }

    /// Continuous distribution given by a closure `d(x1, x2, x1', x2', t, y)`, with the conditions of
    /// [`invariant`](Self::invariant). They are checked when the rates are computed, for each `t` and `y`.
    /// Negative values are taken as 0, as for the frequency. If the distribution does not depend on `t` or `y`,
    /// `invariant` is much faster.
    #[must_use]
    pub fn new(
        distribution: impl Fn(f64, f64, f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self::from_function(Pointwise(distribution))
    }

    /// Continuous distribution given by any [`Function`], with the conditions of
    /// [`invariant`](Self::invariant), or those of [`new`](Self::new) if it is not invariant.
    #[must_use]
    pub fn from_function(distribution: impl Function<4> + 'static) -> Self {
        Self(Kind2::Function(Box::new(distribution)))
    }
}

impl fmt::Debug for Daughters2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Kind2::Function(_) => f.write_str("Function"),
            Kind2::SameComposition(daughters) => {
                f.debug_tuple("SameComposition").field(daughters).finish()
            }
            Kind2::Discrete(fragments) => f.debug_tuple("Discrete").field(fragments).finish(),
        }
    }
}

/// Breakage on a given grid with two internal coordinates. Created by [`Breakage2::on`].
pub struct BreakageTerm2 {
    frequency: Box<dyn Function<2>>,
    grid: Grid2,
    /// Pivots of all cells.
    x: [Vec<f64>; 2],
    /// Number of cells that do not break, because they have no mass: 0 or 1.
    nempty: usize,
    values: Vec<f64>,
    validity: Validity,
    /// None if the fragments do not depend on time or environment.
    distribution: Option<Distribution>,
    fragments: Fragments,
    birth: Vec<f64>,
    death: Vec<f64>,
}

impl BreakageTerm2 {
    fn new(definition: Breakage2, grid: &Grid2) -> Result<Self> {
        let n = grid.ncells();
        let pivots = Pivots2::new(grid, definition.moments, definition.out_of_domain)?;
        let [x1, x2] = grid.pivots();
        let nempty = usize::from(pivots.has_empty_corner());
        let mut fragments = Fragments::new(pivots, grid);
        let distribution = match definition.daughters.0 {
            Kind2::Function(function) => {
                let moments = definition.moments;
                Some(Distribution::new(
                    function,
                    grid,
                    moments,
                    &fragments.pivots,
                ))
            }
            Kind2::SameComposition(daughters) => {
                add_same_composition(&mut fragments, &daughters)?;
                None
            }
            Kind2::Discrete(list) => {
                check_discrete2(&list)?;
                for k in 0..n {
                    fragments.push_fractions(k, &list, false)?;
                }
                None
            }
        };
        if distribution.is_none() {
            (nempty..n).try_for_each(|k| fragments.check(k))?;
        }
        let invariant = definition.frequency.is_invariant()
            && distribution
                .as_ref()
                .is_none_or(|d| d.function.is_invariant());
        let mut term = Self {
            validity: Validity::new(definition.frequency.is_invariant()),
            frequency: definition.frequency,
            x: [
                x1.iter().flat_map(|x| x2.iter().map(|_| *x)).collect(),
                x1.iter().flat_map(|_| x2).copied().collect(),
            ],
            grid: grid.clone(),
            nempty,
            values: vec![0.0; n],
            distribution,
            fragments,
            birth: vec![0.0; n],
            death: vec![0.0; n],
        };
        if invariant {
            // All errors can be found now. Both functions are needed, because the fragments of particles
            // that do not break are not checked
            term.update(0.0, &[])?;
        }
        Ok(term)
    }

    /// Compute the rates of birth and death.
    ///
    /// The functions are evaluated only if `t` or `y` is not the same as in the last call.
    ///
    /// # Arguments
    ///
    /// - `t`: time.
    /// - `u`: cell averages of the number density.
    /// - `y`: environment variables.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells, if a function fails or is not finite, if there is not
    /// enough memory, or if the fragments do not have the volumes of the original particle, or have an
    /// invariant distribution with negative values. The fragments of particles with frequency 0 are not
    /// checked.
    pub fn rates(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<Rates2<'_>> {
        check_len("u", u, self.grid.ncells())?;
        self.update(t, y)?;
        self.birth.fill(0.0);
        let mut loss = [0.0; 2];
        for (k, frequency) in self.values.iter().enumerate() {
            self.death[k] = frequency * u[k];
            if *frequency == 0.0 {
                continue;
            }
            let events = self.death[k] * self.grid.areas()[k];
            for (cell, number) in self.fragments.column(k) {
                self.birth[cell] += number * events;
            }
            for (loss, volume) in loss.iter_mut().zip(self.fragments.losses[k]) {
                *loss += volume * events;
            }
        }
        for (birth, area) in self.birth.iter_mut().zip(self.grid.areas()) {
            *birth /= area;
        }
        Ok(Rates2 {
            birth: &self.birth,
            death: &self.death,
            loss,
        })
    }

    /// Give all derivatives of the net rates to `add(row, column, value)`, where `column` is the index of
    /// `u`, and `row` that of the rate of change. The two rows after the cells are the losses of both volumes.
    /// Values for the same position have to be added. The positions do not depend on the frequency.
    pub(crate) fn add_jacobian(
        &mut self,
        t: f64,
        y: &[f64],
        mut add: impl FnMut(usize, usize, f64),
    ) -> Result<()> {
        self.update(t, y)?;
        let (n, areas) = (self.grid.ncells(), self.grid.areas());
        for (k, &frequency) in self.values.iter().enumerate() {
            add(k, k, -frequency);
            let events = frequency * areas[k];
            for (cell, number) in self.fragments.column(k) {
                add(cell, k, number * events / areas[cell]);
            }
            for (axis, volume) in self.fragments.losses[k].into_iter().enumerate() {
                if volume > 0.0 {
                    add(n + axis, k, volume * events);
                }
            }
        }
        Ok(())
    }

    /// Give all positions where the derivatives can have values to `insert(row, column)`, if they change with
    /// time or environment. Small fragments with a different composition can be outside them.
    #[cfg(feature = "solver")]
    pub(crate) fn variable_positions(&self, mut insert: impl FnMut(usize, usize)) {
        let variable = |d: &Distribution| !d.function.is_invariant();
        if !self.distribution.as_ref().is_some_and(variable) {
            return;
        }
        let ([n1, n2], n) = (self.grid.shape(), self.grid.ncells());
        for (i, j) in (0..n1).flat_map(|i| (0..n2).map(move |j| (i, j))) {
            let column = i * n2 + j;
            // No fragment is larger than the particle
            for row in (0..=i).flat_map(|i| (0..=j).map(move |j| i * n2 + j)) {
                insert(row, column);
            }
            insert(n, column);
            insert(n + 1, column);
        }
    }

    /// Evaluate the functions of the user, and check the fragments of the particles that break.
    fn update(&mut self, t: f64, y: &[f64]) -> Result<()> {
        let invariant = self.frequency.is_invariant();
        let first = self.nempty;
        self.validity.update(t, y, || {
            let values = &mut self.values[first..];
            if !values.is_empty() {
                let x = self.x.each_ref().map(|x| &x[first..]);
                self.frequency.evaluate(x, t, y, values)?;
            }
            check_not_negative("breakage frequency", values, invariant)
        })?;
        if let Some(distribution) = &mut self.distribution {
            distribution.update(t, y, &mut self.fragments)?;
        }
        (0..self.values.len())
            .filter(|&k| self.values[k] != 0.0)
            .try_for_each(|k| self.fragments.check(k))
    }
}

impl fmt::Debug for BreakageTerm2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BreakageTerm2")
            .field("shape", &self.grid.shape())
            .finish_non_exhaustive()
    }
}

/// Fragments of one size.
#[derive(Clone, Copy, Debug)]
struct Fragment {
    number: f64,
    /// Fractions of the volumes of the original particle. If one of these is 0, both fractions are equal.
    fractions: [f64; 2],
    volumes: [f64; 2],
    /// Position between the pivots of each coordinate. It is not used if the fragment is below the first ones.
    targets: [Target; 2],
}

/// Why the fragments of a particle are not valid.
#[derive(Clone, Copy, Debug)]
enum Problem {
    /// The distribution has negative values.
    Negative,
    /// The fragments have these volumes, relative to those of the particle.
    Volumes([f64; 2]),
    /// The particle is pure, and the distribution is a density.
    Pure,
}

/// Numbers of fragments in each cell, for one original particle of each cell. This is a sparse matrix, where
/// the fragments of a particle are a column.
struct Fragments {
    pivots: Pivots2,
    /// Coordinates of the pivots, for the error messages.
    x: [Vec<f64>; 2],
    cells: Vec<usize>,
    numbers: Vec<f64>,
    /// End of each column in `cells` and `numbers`.
    ends: Vec<usize>,
    /// Volumes of the fragments that leave the domain.
    losses: Vec<[f64; 2]>,
    problems: Vec<Option<Problem>>,
    /// The current column with all cells, and an additional row and column for weights of 0.
    column: Vec<f64>,
}

impl Fragments {
    fn new(pivots: Pivots2, grid: &Grid2) -> Self {
        let [n1, n2] = grid.shape();
        Self {
            pivots,
            x: grid.pivots().map(<[f64]>::to_vec),
            cells: vec![],
            numbers: vec![],
            ends: vec![],
            losses: vec![],
            problems: vec![],
            column: vec![0.0; (n1 + 1) * (n2 + 1)],
        }
    }

    /// Remove all columns.
    fn clear(&mut self) {
        self.cells.clear();
        self.numbers.clear();
        self.ends.clear();
        self.losses.clear();
        self.problems.clear();
    }

    /// Cells with fragments of a particle of cell `k`, and their numbers.
    fn column(&self, k: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let start = if k == 0 { 0 } else { self.ends[k - 1] };
        let range = start..self.ends[k];
        let cells = self.cells[range.clone()].iter().copied();
        cells.zip(self.numbers[range].iter().copied())
    }

    /// Pivot of the cell `k`, for the vectors `values` of both coordinates.
    fn pivot(k: usize, values: [&Vec<f64>; 2]) -> [f64; 2] {
        let n2 = values[1].len();
        [values[0][k / n2], values[1][k % n2]]
    }

    /// Volumes of a particle of cell `k`.
    fn parent(&self, k: usize) -> [f64; 2] {
        Self::pivot(k, self.pivots.axes.each_ref().map(|axis| &axis.volumes))
    }

    /// Add the next column, for a particle of cell `k`, from fragments `(z1, z2, number)`.
    fn push_fractions(
        &mut self,
        k: usize,
        fragments: &[(f64, f64, f64)],
        negative: bool,
    ) -> Result<()> {
        let parent = self.parent(k);
        let axes = self.pivots.axes.clone();
        let fragments = fragments.iter().map(|&(z1, z2, number)| {
            let volumes = [z1 * parent[0], z2 * parent[1]];
            // The fraction of a volume that is 0 has no meaning
            let fractions = match parent {
                [_, 0.0] => [z1, z1],
                [0.0, _] => [z2, z2],
                _ => [z1, z2],
            };
            Fragment {
                number,
                fractions,
                volumes,
                targets: [0, 1].map(|axis| axes[axis].assign(volumes[axis])),
            }
        });
        self.push(fragments, negative)
    }

    /// Add the next column. The numbers of fragments are corrected, so that they have both volumes of the
    /// original particle.
    fn push(
        &mut self,
        fragments: impl Iterator<Item = Fragment> + Clone,
        negative: bool,
    ) -> Result<()> {
        let fragments = fragments.filter(|f| f.volumes[0] > 0.0 || f.volumes[1] > 0.0);
        let (a, b) = match correction(fragments.clone()) {
            _ if negative => return self.push_nothing(Some(Problem::Negative)),
            Ok(factors) => factors,
            Err(problem) => return self.push_nothing(Some(problem)),
        };
        let row = self.x[1].len() + 1;
        let mut losses = [0.0; 2];
        // Volumes of the fragments below the first pivot of only `x1`, only `x2`, and both
        let mut small = [[0.0; 2]; 3];
        for fragment in fragments {
            let Fragment {
                number,
                fractions,
                volumes,
                targets,
            } = fragment;
            let number = number * (a + b * (fractions[0] - fractions[1]));
            let total = if self.pivots.contains(volumes) {
                match self.pivots.below(volumes) {
                    [false, false] => {
                        let target = self.pivots.product(number, volumes, targets);
                        add(&mut self.column, row, &target);
                        continue;
                    }
                    [true, false] => &mut small[0],
                    [false, true] => &mut small[1],
                    [true, true] => &mut small[2],
                }
            } else {
                &mut losses
            };
            total[0] += number * volumes[0];
            total[1] += number * volumes[1];
        }
        for volumes in small {
            if let Some(target) = self.pivots.assign_small(volumes) {
                add(&mut self.column, row, &target);
            } else {
                losses[0] += volumes[0];
                losses[1] += volumes[1];
            }
        }

        let count = self.column.iter().filter(|number| **number > 0.0).count();
        if self.cells.try_reserve(count).is_err() || self.numbers.try_reserve(count).is_err() {
            return Err(Error::invalid(
                "grid",
                "not enough memory for the fragments of all cells",
            ));
        }
        for (i, numbers) in self.column.chunks_mut(row).enumerate() {
            for (j, number) in numbers.iter_mut().enumerate() {
                if *number > 0.0 {
                    self.cells.push(i * (row - 1) + j);
                    self.numbers.push(*number);
                }
                *number = 0.0;
            }
        }
        self.ends.push(self.cells.len());
        self.losses.push(losses);
        self.problems.push(None);
        Ok(())
    }

    /// Add a column without fragments.
    #[allow(clippy::unnecessary_wraps)] // The result of `push`
    fn push_nothing(&mut self, problem: Option<Problem>) -> Result<()> {
        self.ends.push(self.cells.len());
        self.losses.push([0.0; 2]);
        self.problems.push(problem);
        Ok(())
    }

    /// Check the fragments of a particle of cell `k`.
    fn check(&self, k: usize) -> Result<()> {
        let Some(problem) = self.problems[k] else {
            return Ok(());
        };
        let [x1, x2] = Self::pivot(k, self.x.each_ref());
        let particle = format!("the fragments of a particle (x1, x2) = ({x1}, {x2})");
        let reason = match problem {
            Problem::Negative => format!("the distribution of {particle} is negative"),
            Problem::Volumes([v1, v2]) => format!(
                "{particle} have {v1} and {v2} times its volumes (x1^m1 and x2^m2); the distribution is \
                 wrong, or too narrow or too steep to be integrated"
            ),
            Problem::Pure => format!(
                "{particle} cannot be described by a density, because it is pure; its breakage frequency \
                 must be 0"
            ),
        };
        Err(Error::invalid("daughters", reason))
    }
}

/// Add particles to a column of [`Fragments`], where each row of the grid has `row` elements.
fn add(column: &mut [f64], row: usize, target: &Target2) {
    let first = target.lower[0] * row + target.lower[1];
    for (first, weights) in [first, first + row].into_iter().zip(target.weights) {
        column[first] += weights[0];
        column[first + 1] += weights[1];
    }
}

/// Factors `a` and `b`, such that the fragments have both volumes of the original particle, if their numbers
/// are multiplied by `a + b (z1 - z2)`, where `z1` and `z2` are their fractions of the volumes.
fn correction(fragments: impl Iterator<Item = Fragment>) -> Result<(f64, f64), Problem> {
    let (mut volumes, mut mixed, mut squares, mut largest) = ([0.0; 2], 0.0, 0.0, 0.0_f64);
    for Fragment {
        number,
        fractions: [z1, z2],
        ..
    } in fragments
    {
        let difference = z1 - z2;
        volumes[0] += number * z1;
        volumes[1] += number * z2;
        mixed += number * difference * z1;
        squares += number * difference * difference;
        largest = largest.max(difference.abs());
    }
    // Solution of a v1 + b sum(n (z1 - z2) z1) = 1 and a (v1 - v2) + b sum(n (z1 - z2)^2) = 0
    let mut ratio = if squares > 0.0 {
        (volumes[1] - volumes[0]) / squares
    } else {
        0.0
    };
    // If all compositions are the same except for rounding, they cannot correct a difference of rounding
    let rounding = (volumes[1] - volumes[0]).abs() <= 2.0 * DISCRETE_TOLERANCE;
    if rounding && (ratio * largest).abs() > VOLUME_TOLERANCE {
        ratio = 0.0;
    }
    let a = 1.0 / (volumes[0] + ratio * mixed);
    let valid = volumes
        .iter()
        .all(|volume| (volume - 1.0).abs() <= VOLUME_TOLERANCE)
        && (ratio * largest).abs() <= VOLUME_TOLERANCE;
    if valid {
        Ok((a, a * ratio))
    } else {
        Err(Problem::Volumes(volumes))
    }
}

/// Add the columns of all cells for fragments with the composition of the original particle.
fn add_same_composition(fragments: &mut Fragments, daughters: &Daughters) -> Result<()> {
    let n = fragments.x[0].len() * fragments.x[1].len();
    match &daughters.0 {
        Kind::Function(_) => Err(Error::invalid(
            "daughters",
            "fragments with the same composition must be defined by the fraction of the volume, not by a \
             function of the internal coordinate",
        )),
        Kind::Discrete(list) => {
            check_discrete(list)?;
            let list: Vec<_> = list.iter().map(|&(z, number)| (z, z, number)).collect();
            (0..n).try_for_each(|k| fragments.push_fractions(k, &list, false))
        }
        Kind::SelfSimilar(function) => {
            let rule = GaussLegendre::new(POINTS);
            let limits = fragments
                .pivots
                .axes
                .each_ref()
                .map(|axis| limits(axis.start, &axis.volumes));
            for k in 0..n {
                // The fragments are on a line, which passes limits of both coordinates
                let parent = fragments.parent(k);
                let mut fractions = vec![0.0, 1.0];
                for (limits, parent) in limits.iter().zip(parent) {
                    let limits = limits.iter().take_while(|limit| **limit < parent);
                    fractions.extend(limits.map(|limit| limit / parent));
                }
                fractions.sort_by(f64::total_cmp);
                fractions.dedup();
                let (z, weights): (Vec<f64>, Vec<f64>) =
                    points(&rule, &fractions, 1.0).into_iter().unzip();
                let mut values = vec![0.0; z.len()];
                function.evaluate([&z], 0.0, &[], &mut values)?;
                let negative = remove_negative(&mut values, true);
                let list: Vec<_> = z
                    .iter()
                    .zip(weights)
                    .zip(values)
                    .map(|((z, weight), value)| (*z, *z, weight * value))
                    .collect();
                fragments.push_fractions(k, &list, negative)?;
            }
            Ok(())
        }
    }
}

fn check_discrete2(fragments: &[(f64, f64, f64)]) -> Result<()> {
    let valid = fragments.iter().all(|&(z1, z2, number)| {
        let fractions = [z1, z2];
        fractions.iter().all(|z| (0.0..=1.0).contains(z))
            && z1 + z2 > 0.0
            && z1 + z2 < 2.0
            && number > 0.0
            && number.is_finite()
    });
    let volume1: f64 = fragments.iter().map(|(z1, _, number)| z1 * number).sum();
    let volume2: f64 = fragments.iter().map(|(_, z2, number)| z2 * number).sum();
    if valid
        && (volume1 - 1.0).abs() < DISCRETE_TOLERANCE
        && (volume2 - 1.0).abs() < DISCRETE_TOLERANCE
    {
        Ok(())
    } else {
        Err(Error::invalid(
            "daughters",
            "the fractions must be from 0 to 1, but not 0 or 1 for both coordinates, the numbers positive, \
             and the sum of the products of fraction and number 1 for each coordinate",
        ))
    }
}

/// Number density of the fragments, and the points where it is evaluated.
struct Distribution {
    function: Box<dyn Function<4>>,
    /// For each coordinate and each of its pivots, the points for particles with this value. Those of a cell
    /// are all pairs of points of both coordinates.
    points: [Vec<Vec<Point>>; 2],
    validity: Validity,
}

/// Point of the quadrature of one coordinate.
#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    weight: f64,
    fraction: f64,
    volume: f64,
    target: Target,
}

impl Distribution {
    fn new(
        function: Box<dyn Function<4>>,
        grid: &Grid2,
        moments: [f64; 2],
        pivots: &Pivots2,
    ) -> Self {
        let rule = GaussLegendre::new(POINTS);
        let points = [0, 1].map(|axis| {
            let (x, pivots) = (grid.pivots()[axis], &pivots.axes[axis]);
            let limits = limits(grid.axes()[axis].edges()[0], x);
            let parents = x.iter().zip(&pivots.volumes);
            let points = parents.map(|(&parent, &parent_volume)| {
                let points = points(&rule, &limits, parent).into_iter();
                let points = points.map(|(x, weight)| {
                    // Rounding must not make the fragment larger than the particle
                    let volume = x.powf(moments[axis]).min(parent_volume);
                    Point {
                        x,
                        weight,
                        fraction: volume / parent_volume,
                        volume,
                        target: pivots.assign(volume),
                    }
                });
                points.collect()
            });
            points.collect()
        });
        Self {
            validity: Validity::new(function.is_invariant()),
            function,
            points,
        }
    }

    fn update(&mut self, t: f64, y: &[f64], fragments: &mut Fragments) -> Result<()> {
        let invariant = self.function.is_invariant();
        let [all1, all2] = &self.points;
        self.validity.update(t, y, || {
            fragments.clear();
            let mut x: [Vec<f64>; 4] = [const { Vec::new() }; 4];
            let mut values = vec![];
            for k in 0..all1.len() * all2.len() {
                let (points1, points2) = (&all1[k / all2.len()], &all2[k % all2.len()]);
                if points1.is_empty() || points2.is_empty() {
                    // One of the pivots is at 0
                    fragments.push_nothing(Some(Problem::Pure))?;
                    continue;
                }
                let pairs = points1
                    .iter()
                    .flat_map(|a| points2.iter().map(move |b| (a, b)));
                let parent = Fragments::pivot(k, fragments.x.each_ref());
                x.iter_mut().for_each(Vec::clear);
                for (a, b) in pairs.clone() {
                    x[0].push(a.x);
                    x[1].push(b.x);
                }
                let n = x[0].len();
                x[2].resize(n, parent[0]);
                x[3].resize(n, parent[1]);
                values.resize(n, 0.0);
                self.function
                    .evaluate(x.each_ref().map(Vec::as_slice), t, y, &mut values)?;
                let negative = remove_negative(&mut values, invariant);
                let all = pairs.zip(&values).map(|((a, b), value)| Fragment {
                    number: a.weight * b.weight * value,
                    fractions: [a.fraction, b.fraction],
                    volumes: [a.volume, b.volume],
                    targets: [a.target, b.target],
                });
                fragments.push(all, negative)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grid1;

    /// The rates are linear in `u`, so the rates of one particle are the derivatives.
    #[test]
    fn derivatives() {
        for at_start in [[false, false], [true, true]] {
            let axis = |n| Grid1::geometric(0.5, 5.0, 1.5, n).unwrap();
            let mut edges = vec![0.0];
            edges.extend(axis(4).edges());
            let start = Grid1::from_edges(edges).unwrap();
            let grid = if at_start[0] {
                Grid2::new(start.clone(), start)
            } else {
                Grid2::new(axis(5), axis(4))
            };
            let grid = grid.pivots_at_start(at_start).unwrap();
            let n = grid.ncells();
            let daughters = Daughters2::new(|_, _, xp1, xp2, _, _| 2.0 / (xp1 * xp2));
            // Pure particles do not break
            let mut term = Breakage2::new(|x1, x2, t, y| t * x1 * x2 * (y[0] + x1), daughters)
                .on(&grid)
                .unwrap();
            let (t, y) = (0.5, [2.0]);
            let mut jacobian = vec![0.0; (n + 2) * n];
            term.add_jacobian(t, &y, |i, j, value| jacobian[i * n + j] += value)
                .unwrap();
            assert!(jacobian.iter().all(|value| value.is_finite()));
            for j in 0..n {
                let mut u = vec![0.0; n];
                u[j] = 1.0;
                let rates = term.rates(t, &u, &y).unwrap();
                let net = rates.birth.iter().zip(rates.death).map(|(b, d)| b - d);
                for (i, rate) in net.chain(rates.loss).enumerate() {
                    let exact = jacobian[i * n + j];
                    assert!((exact - rate).abs() < 1e-13, "{i} {j}: {exact} != {rate}");
                }
            }
        }
    }

    /// The corrected numbers have both volumes, and differences that are too large are found.
    #[test]
    fn corrections() {
        let target = Target {
            lower: 0,
            weights: [1.0, 0.0],
        };
        let fragments = |list: &[(f64, f64, f64)]| -> Vec<Fragment> {
            let fragment = |&(z1, z2, number): &(f64, f64, f64)| Fragment {
                number,
                fractions: [z1, z2],
                volumes: [z1, z2],
                targets: [target; 2],
            };
            list.iter().map(fragment).collect()
        };
        for list in [
            vec![(0.3, 0.3, 1.01), (0.7, 0.7, 1.0)],
            vec![(0.3, 0.6, 1.01), (0.7, 0.4, 1.0)],
            vec![(1.0, 0.0, 0.98), (0.0, 1.0, 1.01)],
            vec![(0.1, 0.2, 0.99), (0.5, 0.1, 1.0), (0.4, 0.7, 1.02)],
        ] {
            let list = fragments(&list);
            let (a, b) = correction(list.iter().copied()).unwrap();
            for k in 0..2 {
                let volume = list.iter().map(|f| {
                    f.number * (a + b * (f.fractions[0] - f.fractions[1])) * f.fractions[k]
                });
                assert!((volume.sum::<f64>() - 1.0).abs() < 1e-14, "{list:?}");
            }
        }
        // Two fractions that are only different by rounding, or within the tolerance
        for (z1, z2) in [(1.0 / 7.0, 1.0 - 6.0 / 7.0), (1.0 / 7.0 - 1e-10, 1.0 / 7.0)] {
            let (a, b) = correction(fragments(&[(z1, z2, 7.0)]).into_iter()).unwrap();
            assert!((a - 1.0).abs() < 1e-8 && b.abs() < f64::EPSILON);
        }
        for list in [
            vec![],
            vec![(0.5, 0.5, 2.2)],
            vec![(0.5, 0.6, 2.0)],
            vec![(0.5, 0.5, f64::NAN)],
            // Both volumes are almost right, but all fragments have the same composition
            vec![(0.5, 0.51, 1.0), (0.5, 0.51, 1.0)],
        ] {
            let result = correction(fragments(&list).into_iter());
            assert!(matches!(result, Err(Problem::Volumes(_))), "{list:?}");
        }
    }
}
