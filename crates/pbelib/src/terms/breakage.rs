//! Breakage, by the fixed pivot method of Kumar and Ramkrishna (1996).

use std::fmt;

use super::{
    Jacobian, LOSS_MOMENT, OutOfDomain, Pivots, Rates, Target, Validity, check_not_negative,
};
use crate::error::{Error, Result, check_len};
use crate::function::{Function, Invariant, Pointwise};
use crate::grid::Grid1;
use crate::quadrature::GaussLegendre;

/// Points of the quadrature in each interval.
pub(super) const POINTS: usize = 4;
/// Largest interval of the quadrature, relative to the particle that breaks.
const MAX_INTERVAL: f64 = 1.0 / 8.0;
/// Largest relative difference between the volume of a particle and that of its fragments. Smaller
/// differences are attributed to the quadrature, and corrected.
pub(super) const VOLUME_TOLERANCE: f64 = 0.05;
/// Negative values of a distribution that are attributed to rounding, relative to the largest value.
const NEGATIVE_TOLERANCE: f64 = 1e-9;

/// Breakage of particles.
///
/// The rate of change of the number density `u` is
///
/// ```text
/// du/dt = ∫(x,∞) d(x, x') b(x') u(x') dx' - b(x) u(x)
/// ```
///
/// where `b(x, t, y)` is the breakage frequency, and `d(x, x', t, y)` is the number density of the
/// fragments `x` of a particle `x'`, see [`Daughters`]. Breakage conserves the moment `m`, which is 1
/// (default) if the internal coordinate is a mass or a volume, and 3 if it is a diameter. Negative
/// values of the frequency are taken as 0, or are an error if the function is
/// [`Invariant`](crate::function::Invariant).
///
/// # Method
///
/// The particles of each cell are taken to be at its center (pivot). A fragment between two pivots is
/// distributed over both, such that the number of particles and the moment `m` are conserved
/// ([Kumar & Ramkrishna, 1996](https://doi.org/10.1016/0009-2509(96)88489-2)). Between the start of the
/// grid and the first pivot, only the moment `m` can be conserved. [`OutOfDomain`] defines what happens
/// to fragments smaller than the grid.
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, terms::{Breakage, Daughters}};
///
/// let grid = Grid1::geometric(0.0, 100.0, 1.1, 80)?;
/// let u = grid.cell_averages(|x| (-x).exp())?;
///
/// let mut term = Breakage::new(|x, _t, y| y[0] * x, Daughters::uniform()).on(&grid)?;
/// let rates = term.rates(0.0, &u, &[2.0])?;
///
/// // The mass is conserved
/// let (birth, death) = (grid.moment(rates.birth, 1.0)?, grid.moment(rates.death, 1.0)?);
/// assert!((birth / death - 1.0).abs() < 1e-12);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Breakage {
    frequency: Box<dyn Function<1>>,
    daughters: Daughters,
    moment: f64,
    out_of_domain: OutOfDomain,
}

impl Breakage {
    /// Define breakage with a closure for the frequency, `b(x, t, y)`.
    #[must_use]
    pub fn new(
        frequency: impl Fn(f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
        daughters: Daughters,
    ) -> Self {
        Self::from_function(Pointwise(frequency), daughters)
    }

    /// Define breakage with any [`Function`] for the frequency.
    #[must_use]
    pub fn from_function(frequency: impl Function<1> + 'static, daughters: Daughters) -> Self {
        Self {
            frequency: Box::new(frequency),
            daughters,
            moment: 1.0,
            out_of_domain: OutOfDomain::default(),
        }
    }

    /// Set the conserved moment (default: 1). It can be fractional.
    #[must_use]
    pub fn moment(mut self, moment: f64) -> Self {
        self.moment = moment;
        self
    }

    pub(crate) fn conserved_moment(&self) -> f64 {
        self.moment
    }

    /// Set what happens to fragments smaller than the grid (default: they are discarded).
    #[must_use]
    pub fn out_of_domain(mut self, rule: OutOfDomain) -> Self {
        self.out_of_domain = rule;
        self
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the grid has negative values, if the moment is not finite and positive, or if the
    /// [`Daughters`] are not valid. The latter can only be checked here if they do not depend on `t` or
    /// `y`, see [`Daughters::invariant`].
    pub fn on(self, grid: &Grid1) -> Result<BreakageTerm> {
        BreakageTerm::new(self, grid)
    }
}

impl fmt::Debug for Breakage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Breakage")
            .field("daughters", &self.daughters)
            .field("moment", &self.moment)
            .field("out_of_domain", &self.out_of_domain)
            .finish_non_exhaustive()
    }
}

/// Fragments formed when a particle breaks.
///
/// The functions of [`invariant`](Self::invariant), [`new`](Self::new) and
/// [`from_function`](Self::from_function) depend on the internal coordinate. Otherwise, the fragments are
/// defined by the fraction `z` of the volume of the original particle that they contain. Here, volume means
/// the conserved quantity `x^m`, for example `z = (x/x')^3` if `x` is a diameter. These definitions are
/// the same for any internal coordinate.
///
/// # Examples
///
/// ```
/// use pbelib::terms::Daughters;
///
/// // Two fragments, with a parabolic distribution of volumes
/// let parabolic = Daughters::self_similar(|z| 12.0 * z * (1.0 - z));
/// // A small fragment with 1% of the volume, and a large one
/// let erosion = Daughters::discrete([(0.01, 1.0), (0.99, 1.0)]);
/// ```
pub struct Daughters(pub(super) Kind);

pub(super) enum Kind {
    Function(Box<dyn Function<2>>),
    SelfSimilar(Box<dyn Function<1>>),
    Discrete(Vec<(f64, f64)>),
}

impl Daughters {
    /// Continuous distribution given by a closure `d(x, x')`, the number density of the fragments `x` of
    /// a particle `x'`. It is only evaluated for `0 < x < x'`, and only once.
    ///
    /// The fragments must have the volume of the original particle: `∫(0,x') x^m d(x, x') dx = x'^m`.
    /// Differences up to 5%, due to the numerical integration, are corrected. Larger ones are an error,
    /// which means that the distribution is wrong or too narrow. Use [`discrete`](Self::discrete) for
    /// very narrow distributions. Negative values are an error too, except for rounding.
    ///
    /// This is checked when the term is prepared for a grid, if the breakage frequency is
    /// [`Invariant`] too. Otherwise, it is checked when the rates are computed, because the fragments of
    /// particles with frequency 0 are not checked.
    #[must_use]
    pub fn invariant(distribution: impl Fn(f64, f64) -> f64 + Send + Sync + 'static) -> Self {
        Self::from_function(Invariant(distribution))
    }

    /// Continuous distribution given by a closure `d(x, x', t, y)`, with the conditions of
    /// [`invariant`](Self::invariant). They are checked when the rates are computed, for each `t` and
    /// `y`. Negative values are taken as 0, as for the frequency. If the distribution does not depend on
    /// `t` or `y`, `invariant` is faster.
    #[must_use]
    pub fn new(
        distribution: impl Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self::from_function(Pointwise(distribution))
    }

    /// Continuous distribution given by any [`Function`], with the conditions of
    /// [`invariant`](Self::invariant), or those of [`new`](Self::new) if it is not invariant.
    #[must_use]
    pub fn from_function(distribution: impl Function<2> + 'static) -> Self {
        Self(Kind::Function(Box::new(distribution)))
    }

    /// Continuous distribution given by the number density `f(z)` of the volume fractions `z`, between
    /// 0 and 1. It must not be negative, and the fragments must have the volume of the original particle:
    /// `∫(0,1) z f(z) dz = 1`, with the tolerances of [`invariant`](Self::invariant).
    #[must_use]
    pub fn self_similar(distribution: impl Fn(f64) -> f64 + Send + Sync + 'static) -> Self {
        Self::self_similar_from_function(Invariant(distribution))
    }

    /// The same as [`self_similar`](Self::self_similar), with any [`Function`]. It is evaluated only
    /// once, for `t = 0` and without environment variables.
    #[must_use]
    pub fn self_similar_from_function(distribution: impl Function<1> + 'static) -> Self {
        Self(Kind::SelfSimilar(Box::new(distribution)))
    }

    /// Two fragments, where all volume fractions have the same probability. This is random scission:
    /// `d(x, x') = 2/x'` if `x` is a volume.
    #[must_use]
    pub fn uniform() -> Self {
        Self::self_similar(|_| 2.0)
    }

    /// Given fragments, as pairs of volume fraction and number of fragments. The sum of the products of
    /// both must be 1.
    #[must_use]
    pub fn discrete(fragments: impl IntoIterator<Item = (f64, f64)>) -> Self {
        Self(Kind::Discrete(fragments.into_iter().collect()))
    }

    /// A number of equal fragments, at least 2.
    #[must_use]
    pub fn equal(number: u32) -> Self {
        // One fragment is not breakage; zero gives an invalid fraction
        let number = if number < 2 { 0.0 } else { f64::from(number) };
        Self::discrete([(1.0 / number, number)])
    }
}

impl fmt::Debug for Daughters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Kind::Function(_) => f.write_str("Function"),
            Kind::SelfSimilar(_) => f.write_str("SelfSimilar"),
            Kind::Discrete(fragments) => f.debug_tuple("Discrete").field(fragments).finish(),
        }
    }
}

/// Distribution that depends on time or environment, or that was not evaluated yet, and the points
/// where it is evaluated.
struct Distribution {
    function: Box<dyn Function<2>>,
    /// Fragments and original particles, for all points of the first cell, then of the second, ...
    x: Vec<f64>,
    xp: Vec<f64>,
    points: Vec<Point>,
    /// Number of points up to the end of each cell.
    ends: Vec<usize>,
    values: Vec<f64>,
    validity: Validity,
}

/// Point of the quadrature.
struct Point {
    weight: f64,
    volume: f64,
    target: Target,
}

/// Breakage on a given grid. Created by [`Breakage::on`].
pub struct BreakageTerm {
    frequency: Box<dyn Function<1>>,
    centers: Vec<f64>,
    widths: Vec<f64>,
    values: Vec<f64>,
    validity: Validity,
    /// None if the fragments do not depend on time or environment.
    distribution: Option<Distribution>,
    fragments: Fragments,
    birth: Vec<f64>,
    death: Vec<f64>,
}

impl BreakageTerm {
    fn new(definition: Breakage, grid: &Grid1) -> Result<Self> {
        let n = grid.ncells();
        let moment = definition.moment;
        let pivots = Pivots::new(grid, moment, definition.out_of_domain)?;
        let mut fragments = Fragments::new(&pivots);
        let distribution = match definition.daughters.0 {
            Kind::Function(function) => Some(Distribution::new(function, grid, moment, &pivots)),
            Kind::SelfSimilar(f) => {
                let rule = GaussLegendre::new(POINTS);
                let limits = limits(pivots.start, &pivots.volumes);
                let all: Vec<Vec<(f64, f64)>> = pivots
                    .volumes
                    .iter()
                    .map(|&parent| points(&rule, &limits, parent))
                    .collect();
                let fractions: Vec<f64> = all
                    .iter()
                    .zip(&pivots.volumes)
                    .flat_map(|(points, parent)| points.iter().map(move |(v, _)| v / parent))
                    .collect();
                let mut values = vec![0.0; fractions.len()];
                f.evaluate([&fractions], 0.0, &[], &mut values)?;
                let mut rest = values.as_mut_slice();
                for (k, (points, &x)) in all.iter().zip(grid.centers()).enumerate() {
                    let (values, after) = rest.split_at_mut(points.len());
                    rest = after;
                    fragments.negative[k] = remove_negative(values, true);
                    for ((volume, weight), value) in points.iter().zip(values) {
                        let number = weight / pivots.volumes[k] * *value;
                        fragments.add(k, number, *volume, &pivots.assign(*volume));
                    }
                    fragments.normalize(k);
                    fragments.check(k, x)?;
                }
                None
            }
            Kind::Discrete(list) => {
                check_discrete(&list)?;
                for (k, &parent) in pivots.volumes.iter().enumerate() {
                    for (fraction, number) in &list {
                        let volume = fraction * parent;
                        fragments.add(k, *number, volume, &pivots.assign(volume));
                    }
                    fragments.normalize(k);
                }
                None
            }
        };
        let invariant = definition.frequency.is_invariant()
            && distribution
                .as_ref()
                .is_none_or(|d| d.function.is_invariant());
        let mut term = Self {
            validity: Validity::new(definition.frequency.is_invariant()),
            frequency: definition.frequency,
            centers: grid.centers().to_vec(),
            widths: grid.widths().to_vec(),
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
    /// If the length of `u` is not the number of cells, if a function fails or is not finite, or if the
    /// fragments do not have the volume of the original particle, or have an invariant distribution with
    /// negative values. The fragments of particles with frequency 0 are not checked.
    pub fn rates(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<Rates<'_>> {
        check_len("u", u, self.widths.len())?;
        self.update(t, y)?;
        self.birth.fill(0.0);
        let mut loss = 0.0;
        for (k, frequency) in self.values.iter().enumerate() {
            self.death[k] = frequency * u[k];
            #[allow(clippy::float_cmp)] // Only exactly 0 means that the particles do not break
            if *frequency == 0.0 {
                continue;
            }
            let events = self.death[k] * self.widths[k];
            for (birth, number) in self.birth.iter_mut().zip(self.fragments.row(k)) {
                *birth += number * events;
            }
            loss += self.fragments.losses[k] * events;
        }
        for (birth, width) in self.birth.iter_mut().zip(&self.widths) {
            *birth /= width;
        }
        Ok(Rates {
            birth: &self.birth,
            death: &self.death,
            loss,
        })
    }

    /// Add the derivatives of the net rate with respect to `u`.
    pub(crate) fn add_jacobian(&mut self, t: f64, y: &[f64], out: &mut Jacobian) -> Result<()> {
        self.update(t, y)?;
        for (k, &frequency) in self.values.iter().enumerate() {
            if frequency == 0.0 {
                continue;
            }
            out.add(k, k, -frequency);
            let loss = self.fragments.losses[k] * frequency * self.widths[k];
            out.add_loss(LOSS_MOMENT, k, loss);
            for (i, number) in self.fragments.row(k).iter().enumerate() {
                out.add(i, k, number * frequency * self.widths[k] / self.widths[i]);
            }
        }
        Ok(())
    }

    /// Evaluate the functions of the user, and check the fragments of the particles that break.
    fn update(&mut self, t: f64, y: &[f64]) -> Result<()> {
        let invariant = self.frequency.is_invariant();
        self.validity.update(t, y, || {
            self.frequency
                .evaluate([&self.centers], t, y, &mut self.values)?;
            check_not_negative("breakage frequency", &mut self.values, invariant)
        })?;
        if let Some(distribution) = &mut self.distribution {
            distribution.update(t, y, &mut self.fragments)?;
        }
        (0..self.values.len())
            .filter(|&k| self.values[k] != 0.0)
            .try_for_each(|k| self.fragments.check(k, self.centers[k]))
    }
}

impl fmt::Debug for BreakageTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BreakageTerm")
            .field("ncells", &self.widths.len())
            .finish_non_exhaustive()
    }
}

/// Numbers of fragments in each cell, for one original particle of each cell.
struct Fragments {
    /// Volumes of the original particles.
    parents: Vec<f64>,
    /// Triangular matrix: cell 0 for a particle of cell 0, cells 0 and 1 for a particle of cell 1, ...
    numbers: Vec<f64>,
    /// Volume of the fragments that leave the domain.
    losses: Vec<f64>,
    /// Volume of all fragments relative to that of the particle, before the normalization.
    volumes: Vec<f64>,
    /// Whether the distribution has negative values that are an error.
    negative: Vec<bool>,
}

impl Fragments {
    fn new(pivots: &Pivots) -> Self {
        let n = pivots.volumes.len();
        Self {
            parents: pivots.volumes.clone(),
            numbers: vec![0.0; n * (n + 1) / 2],
            losses: vec![0.0; n],
            volumes: vec![0.0; n],
            negative: vec![false; n],
        }
    }

    /// Numbers of fragments in the cells `0..=k`.
    fn row(&self, k: usize) -> &[f64] {
        let start = k * (k + 1) / 2;
        &self.numbers[start..=start + k]
    }

    fn row_mut(&mut self, k: usize) -> &mut [f64] {
        let start = k * (k + 1) / 2;
        &mut self.numbers[start..=start + k]
    }

    fn clear(&mut self) {
        self.numbers.fill(0.0);
        self.losses.fill(0.0);
        self.volumes.fill(0.0);
        self.negative.fill(false);
    }

    /// Add fragments of a particle of cell `k`.
    fn add(&mut self, k: usize, number: f64, volume: f64, target: &Target) {
        self.volumes[k] += number * volume / self.parents[k];
        if target.lower == self.parents.len() {
            self.losses[k] += number * target.weights[0];
            return;
        }
        // A fragment can be as large as the particle; then the second weight is 0
        for (cell, weight) in self.row_mut(k)[target.lower..]
            .iter_mut()
            .zip(target.weights)
        {
            *cell += number * weight;
        }
    }

    /// Correct the numbers, so that the fragments have the volume of the original particle.
    fn normalize(&mut self, k: usize) {
        let volume = self.volumes[k];
        self.losses[k] /= volume;
        for number in self.row_mut(k) {
            *number /= volume;
        }
    }

    /// Check that the distribution was not negative, and that the correction was small.
    fn check(&self, k: usize, x: f64) -> Result<()> {
        if self.negative[k] {
            return Err(Error::invalid(
                "daughters",
                format!("the distribution of the fragments of a particle x = {x} is negative"),
            ));
        }
        let volume = self.volumes[k];
        if (volume - 1.0).abs() <= VOLUME_TOLERANCE {
            Ok(())
        } else {
            Err(Error::invalid(
                "daughters",
                format!(
                    "the fragments of a particle x = {x} have {volume} times its volume (x^moment); \
                     the distribution is wrong, or too narrow to be integrated"
                ),
            ))
        }
    }
}

impl Distribution {
    fn new(function: Box<dyn Function<2>>, grid: &Grid1, moment: f64, pivots: &Pivots) -> Self {
        let rule = GaussLegendre::new(POINTS);
        let limits = limits(grid.edges()[0], grid.centers());
        let (mut fragments, mut parents, mut all, mut ends) = (vec![], vec![], vec![], vec![]);
        for (&parent, &parent_volume) in grid.centers().iter().zip(&pivots.volumes) {
            for (x, weight) in points(&rule, &limits, parent) {
                // Rounding must not make the fragment larger than the particle
                let volume = x.powf(moment).min(parent_volume);
                fragments.push(x);
                parents.push(parent);
                all.push(Point {
                    weight,
                    volume,
                    target: pivots.assign(volume),
                });
            }
            ends.push(all.len());
        }
        Self {
            validity: Validity::new(function.is_invariant()),
            function,
            values: vec![0.0; fragments.len()],
            x: fragments,
            xp: parents,
            points: all,
            ends,
        }
    }

    fn update(&mut self, t: f64, y: &[f64], fragments: &mut Fragments) -> Result<()> {
        self.validity.update(t, y, || {
            self.function
                .evaluate([&self.x, &self.xp], t, y, &mut self.values)?;
            fragments.clear();
            let invariant = self.function.is_invariant();
            let mut start = 0;
            for (k, &end) in self.ends.iter().enumerate() {
                let values = &mut self.values[start..end];
                fragments.negative[k] = remove_negative(values, invariant);
                for (point, value) in self.points[start..end].iter().zip(values) {
                    fragments.add(k, point.weight * *value, point.volume, &point.target);
                }
                fragments.normalize(k);
                start = end;
            }
            Ok(())
        })
    }
}

/// Replace negative values of the distribution of the fragments of a particle by 0. If the function is
/// invariant, and they are not due to rounding, they are an error, and the result is `true`. The reason for
/// the difference is that of `check_not_negative`.
pub(super) fn remove_negative(values: &mut [f64], invariant: bool) -> bool {
    let largest = values.iter().fold(0.0, |max: f64, v| max.max(v.abs()));
    let limit = -NEGATIVE_TOLERANCE * largest;
    let negative = invariant && values.iter().any(|v| *v < limit);
    // Not `max`, because NaN has to remain
    for value in values.iter_mut().filter(|v| **v < 0.0) {
        *value = 0.0;
    }
    negative
}

/// Limits of the intervals for the quadrature: 0, the start of the grid, and the pivots. The number of
/// fragments that go to each cell is not smooth there.
pub(super) fn limits(start: f64, pivots: &[f64]) -> Vec<f64> {
    let mut limits = vec![0.0];
    if start > 0.0 {
        limits.push(start);
    }
    limits.extend(pivots.iter().filter(|pivot| **pivot > 0.0));
    limits
}

/// Points and weights to integrate from 0 to `parent`, which is one of the limits.
pub(super) fn points(rule: &GaussLegendre, limits: &[f64], parent: f64) -> Vec<(f64, f64)> {
    let mut points = Vec::new();
    for pair in limits.windows(2).take_while(|pair| pair[1] <= parent) {
        let (a, width) = (pair[0], pair[1] - pair[0]);
        // At most 8 parts, because the width is at most that of the particle
        let parts = (width / (parent * MAX_INTERVAL)).ceil().max(1.0);
        let mut part = 0.0;
        while part < parts {
            let (left, right) = (part / parts, (part + 1.0) / parts);
            points.extend(rule.points(a + left * width, a + right * width));
            part += 1.0;
        }
    }
    points
}

pub(super) fn check_discrete(fragments: &[(f64, f64)]) -> Result<()> {
    let valid = fragments
        .iter()
        .all(|(z, number)| *z > 0.0 && *z < 1.0 && *number > 0.0 && number.is_finite());
    let volume: f64 = fragments.iter().map(|(z, number)| z * number).sum();
    if valid && (volume - 1.0).abs() < 1e-9 {
        Ok(())
    } else {
        Err(Error::invalid(
            "daughters",
            "the fractions must be between 0 and 1, the numbers positive, and the sum of their \
             products 1; equal fragments must be at least 2",
        ))
    }
}
