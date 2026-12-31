# The statistics

This page builds `cryospectra`'s statistics up from two you know, the power spectrum and the FSC. The
[examples](examples/polyspectra.md) show what they are good for.

## Where these statistics come from

The statistics beyond the power spectrum are standard tools in **cosmology**, where they measure
structure in the cosmic microwave background and in the distribution of galaxies. `cryospectra` adapts
them to cryo-EM, and computes them as the cosmology codes do, from products of band-pass filtered
maps (see the references at the end). This page borrows some of cosmology's vocabulary too
(Gaussian, non-Gaussian, connected), because it names exactly what these statistics measure.

## Starting point: the power spectrum and the FSC

Write $F(\mathbf p)$ for a map's Fourier coefficient at spatial frequency $\mathbf p$, as returned
by `rfftn`. Over a resolution shell $k$, the power spectrum and the FSC are

$$
P(k) = \big\langle |F(\mathbf p)|^2 \big\rangle_{\mathbf p \in k} ,
$$

$$
\mathrm{FSC}(k) = \frac{\mathrm{Re} \sum_{\mathbf p \in k} F_a(\mathbf p)\, F_b^*(\mathbf p)}
{\sqrt{\sum_{\mathbf p \in k} |F_a|^2 \,\sum_{\mathbf p \in k} |F_b|^2}} .
$$

Both multiply **two** Fourier coefficients whose frequencies cancel: for a real map,
$F(\mathbf p)^* = F(-\mathbf p)$ (Friedel symmetry), so $|F(\mathbf p)|^2 = F(\mathbf p) F(-\mathbf p)$.
Multiplying coefficients whose frequencies add up to zero is what makes an average
independent of where the structure sits in the box.

## Three and four coefficients

The same idea extends to more coefficients:

- **Three**: two frequencies $\mathbf p_1$ and $\mathbf p_2$ and their sum $\mathbf K = \mathbf p_1 + \mathbf p_2$,
  in the product $F(\mathbf p_1) F(\mathbf p_2) F(\mathbf K)^*$. The three frequencies form a
  **triangle**. Averaged over triangles with sides in shells $k_1$, $k_2$ and $k_3$, this is the
  binned **bispectrum** $B(k_1, k_2, k_3)$ [4, 5].
- **Four**: two pairs that add up to the same $\mathbf K$, $\mathbf p_1 + \mathbf p_2 = \mathbf p_3 + \mathbf p_4 = \mathbf K$,
  in the product $F(\mathbf p_1) F(\mathbf p_2) F(\mathbf p_3)^* F(\mathbf p_4)^*$. The four frequencies form a
  **quadrilateral** with diagonal $\mathbf K$. Averaged over quadrilaterals with sides in four shells and diagonal
  length in a bin of $|\mathbf K|$, this is the **trispectrum** $T(k_1, k_2, k_3, k_4; |\mathbf K|)$.

`cryospectra` calls a triangle or quadrilateral a **configuration**, its frequencies its **legs**, and
the power spectrum, bispectrum and trispectrum together the **polyspectra**.

**With two maps,** as for the FSC, the legs are shared between them: for four coefficients, map $a$
supplies $\mathbf p_1$ and $\mathbf p_2$ (on shells $k_1$ and $k_2$) and map $b$ supplies
$\mathbf p_3$ and $\mathbf p_4$ (on shells $k_3$ and $k_4$). For three, map $a$ supplies
$\mathbf p_1$ and $\mathbf p_2$, and map $b$ the coefficient at their sum $\mathbf K$. Maps are
labelled by letters, $F_a$ and $F_b$; numbers label legs and shells.

Why look at these? The power spectrum and the FSC ignore how the phases of coefficients at
*different* frequencies relate, and that is where a structure's shape lives: a map with randomized
phases has the same power spectrum but no structure. Averaged over such randomizations, the
bispectrum is zero, and the trispectrum reduces to products of power spectra. Anything beyond that
measures how detail at different resolutions is arranged together.

Cosmologists call a field whose Fourier phases are independent and random **Gaussian**: its
power spectrum describes it completely. Departures from it, **non-Gaussianity**, are exactly
what the bispectrum and the connected trispectrum measure. A protein map is strongly
non-Gaussian; noise is Gaussian.

## Pair maps: a real-space picture

For two shells $k_1$ and $k_2$, the **pair map** adds up, at each frequency $\mathbf K$, the
products of one coefficient from each shell that reach it:

$$
Q_{k_1 k_2}(\mathbf K) = \frac{1}{N} \sum_{\substack{\mathbf p_1 \in k_1,\ \mathbf p_2 \in k_2 \\ \mathbf p_1 + \mathbf p_2 = \mathbf K}} F(\mathbf p_1)\, F(\mathbf p_2) ,
$$

with $N$ the number of voxels. In real space, it is simply the map band-pass filtered to shell
$k_1$, times the map band-pass filtered to shell $k_2$, which is how `cryospectra` computes it, as
PolyBin3D does [4]. The
trispectrum compares pair maps; the bispectrum compares a pair map with the map itself.

$|\mathbf p_1 + \mathbf p_2|$ must stay below Nyquist, or the pair map would wrap around the box.
`FrequencyGrid.valid_shell_pairs` lists the pairs of shells a box allows.

## The scale of comparison $|\mathbf K|$

$|\mathbf K|$ is a spatial frequency, so $1/|\mathbf K|$ is a length: the distance over which the
pair map compares how fine detail is arranged. Small $|\mathbf K|$ compares the arrangement over
long distances, large $|\mathbf K|$ over short ones.

This is what lets the TSC tell kinds of difference apart. Shifting part of a structure by
$\mathbf u$ multiplies its Fourier coefficients by phases $e^{-2\pi i \mathbf p \cdot \mathbf u}$,
so a pair product picks up $e^{-2\pi i \mathbf K \cdot \mathbf u}$, which depends only on
$\mathbf K$. Comparisons over distances much longer than the shift hardly notice it. Material that
is added or removed, on the other hand, is missing at every scale. So between two maps, motion
shows up mostly at large $|\mathbf K|$, and a change in composition at every $|\mathbf K|$.

## The disconnected part

Some quadrilaterals have legs that simply pair up, so that their product splits into two power
spectra, $|F(\mathbf p_1)|^2 |F(\mathbf p_2)|^2$: the same for any map with that power spectrum,
phases randomized or not. This is the **disconnected** (or *Gaussian*) part of the trispectrum:
all a Gaussian field has. There are two ways to pair up:

- **A:** $\mathbf p_3 = \mathbf p_1$ and $\mathbf p_4 = \mathbf p_2$, possible when map $b$'s shells
  are map $a$'s, $(k_3, k_4) = (k_1, k_2)$;
- **B:** $\mathbf p_3 = \mathbf p_2$ and $\mathbf p_4 = \mathbf p_1$, possible when they are swapped,
  $(k_3, k_4) = (k_2, k_1)$.

With equal shells, $k_1 = k_2$, both are possible, and the quadrilaterals with
$\mathbf p_1 = \mathbf p_2$ satisfy both; they are counted once. The **connected** trispectrum
removes the disconnected part, keeping only what the power spectrum does not already determine:
the non-Gaussian part. A bispectrum has no disconnected part.

## The shell correlation of four coefficients: the TSC

The FSC normalizes the cross power spectrum of two maps so that it lies between $-1$ and $1$: it is
the cosine between two objects of the same kind, one from each map (the two maps' coefficients on
a shell). That is what makes it 1 for identical maps, unchanged when the maps are swapped or
scaled, and bounded by 1. `cryospectra` calls a statistic with these properties a **shell
correlation**. The trispectral shell correlation (TSC) is one for four coefficients.

**TSC.** The FSC of the two maps' pair maps: map $a$'s on shells $(k_1, k_2)$ against map $b$'s on the
same shells, per bin of $|\mathbf K|$. Written as a sum over quadrilaterals,

$$
\begin{aligned}
S_{ab} &= \sum_{\substack{\mathbf p_1 + \mathbf p_2 = \mathbf p_3 + \mathbf p_4 = \mathbf K \\ |\mathbf K| \in \kappa}} F_a(\mathbf p_1)\, F_a(\mathbf p_2)\, F_b^*(\mathbf p_3)\, F_b^*(\mathbf p_4) \\
&= N^2 \sum_{|\mathbf K| \in \kappa} Q_{aa}(\mathbf K)\, Q^*_{bb}(\mathbf K) ,
\end{aligned}
$$

and $S_{aa}$, $S_{bb}$ the same for each map with itself,

$$
\mathrm{TSC}(k_1, k_2; |\mathbf K|) = \frac{\mathrm{Re}\, S_{ab}}{\sqrt{S_{aa}\, S_{bb}}} .
$$

Like the FSC, the TSC lies between $-1$ and $1$, is 1 for identical maps, and does not change when
the maps are swapped or scaled.

**Two pairings.** Above, each pair map is built from one map: $Q_{aa}$ against $Q_{bb}$
(`pairing="self"`, the default). A pair map can also take a leg from each map, and the **cross
TSC** compares $Q_{ab}$ against $Q_{ba}$, the same combination with the maps' roles swapped
(`pairing="cross"`): it asks whether combining the two maps' detail across resolutions gives the
same result whichever map supplies which resolution. It has the same properties, and is `nan`
for $k_1 = k_2$, where $Q_{ab} = Q_{ba}$ for any two maps. These are the only two ways to build a
shell correlation from two maps' pair maps: the second pair map must be the first with the maps
swapped.

**Connected TSC.** Each sum minus its disconnected part $D$, the quadrilaterals whose legs pair up:

$$
\mathrm{TSC}_c = \frac{\mathrm{Re}\,(S_{ab} - D_{ab})}{\sqrt{(S_{aa} - D_{aa})(S_{bb} - D_{bb})}} ,
$$

$$
D_{xy} = m \sum_{|\mathbf K| \in \kappa} \sum_{\mathbf p_1 + \mathbf p_2 = \mathbf K} C_{xy}(\mathbf p_1)\, C_{xy}(\mathbf p_2) - [\text{all equal}] \sum_{\substack{\mathbf p \in k_1 \\ |2\mathbf p| \in \kappa}} C_{xy}(\mathbf p)^2 ,
$$

for $x, y \in \{a, b\}$, with $C_{xy}(\mathbf p) = F_x(\mathbf p) F_y^*(\mathbf p)$, $m$ the number
of pairings (1, or 2 for equal shells), and the last term counting the quadrilaterals with
$\mathbf p_1 = \mathbf p_2$ once. The disconnected parts are exactly what the FSC measures, so the
connected TSC reports only what the FSC cannot. Independent noise leaves it unbiased on average, so
it does not decrease with noise the way the FSC does. As a ratio of differences it is not strictly
bounded by 1: values slightly above 1 occur, from noise, when two maps agree closely. Bins where a
map's connected part is a small share of its sum (below `minimum_connected_fraction`, 0.2 by
default) are `nan`.

**Only on the diagonal.** The configuration above, where map $b$'s legs lie on map $a$'s shells, is what
`cryospectra` calls the **diagonal**. Map $b$'s pair map can also take other shells, $(k_3, k_4)$,
across the same $\mathbf K$, but then the two pair maps are different objects: the value is not 1
for identical maps, nor unchanged when the maps are swapped. Such configurations are
cross-trispectra rather than shell correlations: `BinnedTrispectrum(grid, k1, k2, k3, k4)` computes
them, `estimate_polyspectrum` reads them (see [Correlations and normalized
polyspectra](#correlations-and-normalized-polyspectra)), and `correlate_shells` refuses them.
`FrequencyGrid.valid_shell_quadruplets` lists every configuration, and `sums.diagonal()` picks out
the diagonal ones.

**Adding bins first.** As for an FSC over a range of shells, sums are added (over shells, bins or
maps) before a ratio is taken. Added over every $|\mathbf K|$, the TSC is the correlation of the
two pair maps as whole maps.

## No shell correlation of three coefficients

A shell correlation compares two objects of the same kind, one from each map. Three legs cannot be
split that way: a three-point sum always pairs a two-leg product with a single field, such as map
$a$'s pair map with map $b$'s coefficients. Such a ratio depends on the order of the maps and is not 1
for identical maps, so the bispectrum has no shell correlation. It is a spectrum: the estimators
compute it, and its cross-bispectra between maps, and `estimate_polyspectrum` reads it, normalized
either way (below).

## Correlations and normalized polyspectra

Every estimator returns **sums**: a cross sum, the two self sums (each map's own version of the
objects being multiplied), and the number of configurations. Two readers combine them:

| Reader | Question | Value |
| --- | --- | --- |
| `correlate_shells(sums)` | how alike are two maps? | the shell correlation: the FSC, or the TSC on the diagonal |
| `estimate_polyspectrum(sums)` | how much structure is there? | the polyspectrum in physical units, averaged over each bin's configurations |
| `estimate_polyspectrum(sums, normalization="power")` | the same, relative to the maps' own power | the cross sum over the geometric mean of the self sums: dimensionless, unchanged when a map is scaled |

`correlate_shells` gives a value only where it is a shell correlation, and refuses the rest. The
normalized polyspectrum is defined for every statistic. Where both apply they are the same number;
elsewhere the normalized polyspectrum is not 1 for identical maps, and for a single map it
describes that map:

- **the bicoherence**, the bispectrum normalized by power: for one map, how strongly its detail on
  shells $k_1$ and $k_2$ combines into its detail on $k_3$, at most 1;
- **multipole coefficients**, each multipole relative to the monopole's self sums (below);
- **the parity-odd trispectrum**, a measure of handedness ([Parity](#parity-the-hand-of-a-map));
- **cross-trispectra off the diagonal**.

Both normalizations come from the same sums, so choosing one costs nothing.

## Multipoles: resolving by shape

Binning by $|\mathbf K|$ sorts quadrilaterals by one length. **Multipoles** sort them by *shape*
instead: the angles between their legs are expanded in a basis of functions that do not change when
the whole quadrilateral is rotated (an **isotropic basis**), and each coefficient of that expansion
is a multipole, much as a function on a sphere has spherical-harmonic coefficients. $|\mathbf K|$
is then added over.

**The basis.** In 3D it is that of Cahn and Slepian [1], a function of three leg directions labelled
$(\ell_1, \ell_2, \ell_3)$ and normalized so that $\mathcal P_{000} = 1$:

$$
\mathcal P_{\ell_1 \ell_2 \ell_3}(\hat{\mathbf p}_1, \hat{\mathbf p}_2, \hat{\mathbf p}_3) \propto \sum_{m_1 m_2 m_3} \begin{pmatrix} \ell_1 & \ell_2 & \ell_3 \\ m_1 & m_2 & m_3 \end{pmatrix} \prod_{i=1}^{3} Y_{\ell_i m_i}(\hat{\mathbf p}_i) .
$$

In 2D it is the real form [2]: $\sqrt 2 \cos$ and $\sqrt 2 \sin$ of
$m_1 \theta_1 + m_2 \theta_2 + m_3 \theta_3$, with $m_1 + m_2 + m_3 = 0$. The $(0, 0, 0)$
multipole, the **monopole**, weights every quadrilateral equally.

**Multipoles of two maps.** Each quadrilateral of the TSC is weighted by $\mathcal P_\Lambda$,
with $\Lambda = (\ell_1, \ell_2, \ell_3)$, and every multipole is normalized by the monopole's
sums of each map with itself, the only ones that are always positive:

$$
\zeta^{\Lambda}_{xy} = \sum_{\square} F_x(\mathbf p_1)\, F_x(\mathbf p_2)\, F_y^*(\mathbf p_3)\, F_y^*(\mathbf p_4)\, \mathcal P_{\Lambda}(\hat{\mathbf p}_1, \hat{\mathbf p}_2, \hat{\mathbf p}_3) ,
$$

$$
\hat\zeta^{\Lambda}_c = \frac{\mathrm{Re}\,(\zeta^{\Lambda}_{ab} - D^{\Lambda}_{ab})}
{\sqrt{(\zeta^{000}_{aa} - D^{000}_{aa})(\zeta^{000}_{bb} - D^{000}_{bb})}} ,
$$

with the sum over the same quadrilaterals as the TSC, every $|\mathbf K|$ included. The monopole is
the TSC added over every $|\mathbf K|$; the other multipoles are coefficients, not shell
correlations, since their weights take both signs.

**Computing them.** Multipole statistics take a **`HarmonicBasis`**, which holds the basis functions:

```python
basis = cryospectra.HarmonicBasis(max_l=2)          # every multipole with leg degrees up to 2
estimator = cryospectra.MultipoleTrispectrum(grid, k1, k2, basis=basis)
sums = estimator(rfft_1, rfft_2)
coefficients = cryospectra.estimate_polyspectrum(sums, normalization="power")  # every multipole
tsc = cryospectra.correlate_shells(sums)    # the monopole: the TSC over every |K|
estimator.multipole_names       # ('l=(0,0,0)', 'l=(0,1,1)', ...): the order of the last axis
estimator.multipole_parities    # 'even' or 'odd' under a mirror image, per multipole
```

The monopole always comes first, and a lower `max_l` gives exactly the first multipoles of a higher
one, so a particular multipole is chosen by indexing. Calling the basis evaluates every function at
once, `basis(p1, p2, p3)` for unit vectors of the free legs: weighting each configuration's product
of coefficients by these values and summing reproduces the estimator's multipoles.

**What the multipoles see.** Given the shells, each diagonal of a quadrilateral depends on one angle,

$$
\begin{aligned}
|\mathbf K|^2 &= k_1^2 + k_2^2 + 2 k_1 k_2\, \hat{\mathbf p}_1 \cdot \hat{\mathbf p}_2 , \\
|\mathbf p_1 - \mathbf p_3|^2 &= k_1^2 + k_3^2 - 2 k_1 k_3\, \hat{\mathbf p}_1 \cdot \hat{\mathbf p}_3 ,
\end{aligned}
$$

and the multipoles that depend on those angles alone are Legendre polynomials of them. So the
$(\ell, \ell, 0)$ multipoles describe $|\mathbf K|$ (as the binned TSC does), the $(\ell, 0, \ell)$
multipoles the second diagonal, which binning cannot resolve, and the multipoles that couple all
three directions the shape beyond both.

**Parity.** Some multipoles change sign when the map is replaced by its mirror image
(**parity-odd**); the others do not (**parity-even**) [1]. Parity-odd multipoles therefore measure a
map's **hand**, which the FSC and the power spectrum cannot: in 3D, those with odd
$\ell_1 + \ell_2 + \ell_3$; in 2D, the sine multipoles.

**Disconnected parts** use the same pairings as before. With $\mathbf p_3 = \mathbf p_1$, a pairing
falls in the $(\ell, 0, \ell)$ multipoles alone; with $\mathbf p_3 = \mathbf p_2$, it spreads over
many.

**Bispectrum multipoles.** The same idea for three coefficients: the angle between the two legs,
$\hat{\mathbf p}_1 \cdot \hat{\mathbf p}_2$, is expanded in Legendre polynomials,
$\sqrt{2\ell + 1}\, P_\ell$ (in 2D, $1$, $\sqrt 2 \cos \ell(\theta_1 - \theta_2)$ and
$\sqrt 2 \sin \ell(\theta_1 - \theta_2)$), with the third leg anywhere.
`MultipoleBispectrum(grid, k1, k2, basis=basis)` and `cryospectra.bispectrum(..., basis=basis)`
compute them, with the same `HarmonicBasis`. A 3D bispectrum cannot measure the hand, because a
triangle is flat: its mirror image is a rotation of it.

**Finding the literature.** In cosmology, these are the *multipoles of the N-point correlation
functions in the isotropic basis* [1, 2, 3]. One caution: "bispectrum multipoles" in cosmology
usually means multipoles in the angle to the observer's *line of sight*, which has no counterpart in
cryo-EM.

## Rotating multipoles: resolving by orientation

The multipoles above are isotropic: rotating a map leaves them unchanged, so they compare how
detail is arranged, not which way it points. Rotating multipoles keep the orientation.

**Rotation degree.** The harmonics of the legs' directions combine into functions of a total
degree $L$, the rotation degree, by the coupling rules of angular momentum [11, 12]. The
functions of degree $L = 0$ are the isotropic ones. For $L > 0$ they come in blocks of $2L + 1$
that turn into each other when every direction rotates together, exactly as the $2L + 1$ spherical
harmonics of degree $L$ do. In 2D a block is the cosine and sine of the total phase, which turn
into each other at $L$ times the rotation angle. With three legs, as in the trispectrum, legs 1
and 2 couple first, to an intermediate degree $\ell_{12}$, and then with leg 3: the tripolar
spherical harmonics [11].

**A note on "anisotropic".** In cosmology, anisotropic multipoles describe dependence on the angle
to the line of sight. The statistics of a survey are symmetric about that one axis, so a reduced
expansion suffices: Legendre polynomials of the angle for the power spectrum [15], and tripolar
harmonics coupled to the line of sight for the bispectrum [16]. A cryo-EM map has no such
symmetry, so `cryospectra` keeps every component of every block. Cosmology's multipoles about an
axis $\hat{\mathbf n}$ are a special case: combine each block with the harmonics of
$\hat{\mathbf n}$. Normalization conventions differ across the literature (by factors of
$2\ell + 1$, for instance).

**Nothing is lost.** Products of the legs' harmonics form a complete basis for functions of the
legs' directions, and coupling them to rotation degrees is an orthogonal change of basis, so the
expansion is exact. With `max_L` equal to the number of legs times `max_l`, it is complete up to leg
degree `max_l`; the only approximations are the degree limits and the binning into shells. On a
small shell, though, the few grid points offer too few directions to tell high degrees apart: high
degrees are meaningful only on shells with enough points.

**Choosing the multipoles.** A `HarmonicBasis` sets the leg degrees and the rotation degrees,
either as maxima or as exact sets:

```python
directions = HarmonicBasis(max_l=4, max_L=4)    # one leg: every direction up to degree 4
basis = HarmonicBasis(l=(0, 2), L=(0, 2))       # leg degrees 0 and 2, rotation degrees 0 and 2
power_sums = cryospectra.MultipolePowerspectrum(grid, directions)(rfft_1, rfft_2)
four_point = cryospectra.MultipoleTrispectrum(grid, k1, k2, basis=basis)(rfft_1, rfft_2)
```

Both sets include 0, because the monopole normalizes every multipole. With one leg (the power
spectrum and FSC), a direction's degree is its rotation degree, so the two must be equal. Names
read as `l=(2,2) L=2 m=-1` (leg degrees, rotation degree, component) in 3D and `m=(2,-1) cos` in
2D.

**FSC multipoles.** `estimate_polyspectrum(power_sums, normalization="power")` resolves each shell's
cross power by direction and divides by the monopole sums of each map with itself, so the monopole
is the FSC. The other multipoles are coefficients rather than correlations (their weights take both
signs), and say how the agreement between two maps depends on direction: a quadrupole, for instance,
appears when resolution differs along one axis, as with preferred orientation. The 3D FSC [17]
measures directional resolution over cones of directions; the harmonics here are a related but
different approach. Odd degrees read the imaginary part of the cross power, and vanish for a map
compared with itself.

**Rotating multipoles of the bispectrum and trispectrum.** The same functions resolve the
bispectrum and trispectrum by orientation. Normalized by power, every multipole is divided by the
monopole's self sums, which do not change when the maps rotate, so neither does the
normalization.

**Rotating results.** `cryospectra.rotate_multipoles(sums, rotation)` gives the sums of the maps
rotated by `rotation`, without recomputing them: rotation-0 multipoles stay as they are and each
block is multiplied by its rotation matrix, the real Wigner D-matrix [13, 14]. A rotation is a
3 x 3 matrix or a unit quaternion with the scalar first, acting actively (a feature at $\mathbf x$
moves to $R\mathbf x$); in 2D, an angle in radians. It takes one rotation; for many, use `jax.vmap`.

**Two properties of the grid:**

- *Read rotating multipoles up to Nyquist.* Beyond Nyquist, shells extend past the faces of the
  frequency cube, and only directions towards its corners remain, so the shell is anisotropic
  because of the box. At Nyquist itself, $\mathbf p$ and $-\mathbf p$ are the same grid point,
  so the direction is ambiguous. Below Nyquist, every direction is sampled.
- *The lattice term.* A shell's grid points sit on a cubic (in 2D, square) lattice and share its
  symmetry, so even a perfectly isotropic map has small rotating multipoles at the degrees that
  symmetry allows: cubic combinations of degree 4, 6, 8, ... in 3D, and orders 4, 8, ... in 2D.
  Degrees 1, 2, 3 and 5 are free of it, the quadrupole included. For the power spectrum, the
  same estimator applied to a uniform field gives the term exactly, and `deconvolve` removes it
  (see [Deconvolution](#deconvolution)).

**Cost.** Every estimator works from band-passed maps of the whole box, built with FFTs. With $N$
voxels and $C$ harmonic components per leg, $C = (\ell_{\max} + 1)^2$ in 3D for every degree up to
$\ell_{\max}$ and $2\ell_{\max} + 1$ in 2D:

| Estimator | Work | Memory |
| --- | --- | --- |
| power spectrum, FSC | $O(N \log N)$, once | $O(N)$ |
| binned bispectrum and trispectrum | $O(N \log N)$ per pair of shells | $O(N)$ |
| bispectrum multipoles | $O(C N \log N + C^2 N)$ per pair of shells | $O(C N)$ |
| trispectrum multipoles | $O(C N \log N + C^3 N)$ per configuration of shells | $O(C N)$ |

So a binned spectrum costs a few FFTs of the box per pair of shells, and its memory is a few
copies of the box, whatever the number of shells. Multipoles cost about $C$ times more FFTs, and
the products of every leg's harmonics soon dominate: $C^2$ for the bispectrum, $C^3$ for the
trispectrum. Each leg's $C$ maps set their memory.

The leg degrees `l` set $C$, so they are the knob for both. Configurations of shells run one at a
time by default; `BatchSizes(shell=...)` computes several at once, much faster on a GPU at
proportionally more memory, and `BatchSizes(harmonic=...)` builds each leg's maps a few harmonics
at a time, for less memory at the cost of more FFTs (see the
[execution options](api/execution.md)).
The rotation degrees `L` only choose which multipoles are returned, and cost almost nothing. The
power spectrum, the bispectrum and the 2D trispectrum take any degree; the 3D trispectrum stops at
2, its work growing as $C^3$.

**One pattern for every estimator.** Each estimator adds products of Fourier coefficients over
configurations, binned by the lengths of the legs and weighted by a function of their
directions: the constant function for the binned estimators, the functions of a `HarmonicBasis`
for the multipole estimators. The multipole estimators leave one length free, summed over:

| Order | Directions weighted | Length summed over | The monopole equals |
| --- | --- | --- | --- |
| power spectrum | $\hat{\mathbf p}$ | none | the binned power spectrum |
| bispectrum | $\hat{\mathbf p}_1, \hat{\mathbf p}_2$ | the third leg, $\lvert\mathbf p_3\rvert$ | the binned bispectrum, summed over $k_3$ |
| trispectrum | $\hat{\mathbf p}_1, \hat{\mathbf p}_2, \hat{\mathbf p}_3$ | the diagonal, $\lvert\mathbf K\rvert$ | the binned trispectrum sums, added over $\lvert\mathbf K\rvert$ |

The free length is not lost: for given $k_1$ and $k_2$ it is fixed by the angle between the first
two legs, which the multipoles resolve.

## Deconvolution

A multipole is meant to be a coefficient of a polyspectrum's angular dependence. The estimators
compute sums over the grid's Fourier points, and on a grid those points sample directions
unevenly, with the lattice's symmetry. So each sum responds a little to every multipole, not only
its own. For one shell (or one configuration of shells), the expected sums are

$$
\langle s_j \rangle = \sum_k R_{jk}\, c_k ,
$$

with $c_k$ the true multipoles and $R$ the **response matrix**: $R_{jk}$ is the average, over the
grid's points, of the product of functions $j$ and $k$. Evenly sampled directions would give the
identity; the grid gives small off-diagonal entries. Deconvolving applies $R^{-1}$, so that the
multipoles are the coefficients themselves.

The name is literal. A sum over a shell's grid points weights each direction by the grid's
sampling, an *angular window*, and multiplying a function by a window convolves its harmonic
coefficients, as multiplying a map by a mask convolves its Fourier coefficients. Deconvolution
undoes that convolution.

**An example.** Power with no direction dependence has no anisotropic multipoles. On a $32^3$
grid, with multipoles up to degree 4:

```python
grid = cryospectra.FrequencyGrid((32, 32, 32))
basis = cryospectra.HarmonicBasis(max_l=4, max_L=4)
flat = jnp.ones(grid.rfftn_shape, complex)  # the same power in every direction
sums = cryospectra.MultipolePowerspectrum(grid, basis)(flat)
deconvolved = cryospectra.deconvolve(sums, cryospectra.GridDeconvolution())
```

On shell 10, relative to the monopole, the sums show degree-4 multipoles `l=(4,) L=4 m=0` at
0.012 and `m=4` at 0.010: the cubic lattice's own symmetry (their ratio, $\sqrt{5/7}$, is that
of the cubic combination of degree-4 harmonics). The deconvolved sums show none, to rounding.

**Where it applies.**

- Multipole power spectra and bispectra, and trispectra in the three-shell form. A binned
  estimate is the monopole alone, and an anisotropic signal leaks into it as into every multipole;
  to remove that, estimate multipoles that cover the anisotropy, deconvolve, and read the
  monopole. The one-shot functions take it as a keyword:
  `cryospectra.powerspectrum(rfft, grid, basis=basis, deconvolution=cryospectra.GridDeconvolution())`.
- Degrees 1, 2, 3 and 5 are free of the lattice term (the quadrupole included), so for them the
  correction is small; it matters for degrees the lattice's symmetry allows.
- Deconvolved multipoles describe the continuum, so `rotate_multipoles` applies to them for any
  rotation; deconvolve first, then rotate.
- A configuration whose points are too few for the basis (a small shell, a high degree) gives a
  nearly singular response, and its values are `nan` rather than amplified noise.
- The response is computed once per grid, basis and configuration; applying it is a small
  solve per configuration.

For unweighted sums and a flat spectrum, $R$ is PolyBin3D's Fisher matrix with discreteness
included [4]: the same normalization, by another name.

## Parity: the hand of a map

A map and its mirror image have the same power spectrum, bispectrum and (parity-even) trispectrum:
the lowest order that can tell them apart is four coefficients, through the **triple product** of
three legs, $\hat{\mathbf p}_1 \cdot (\hat{\mathbf p}_2 \times \hat{\mathbf p}_3)$, which changes
sign under a mirror image [7]. Besides the parity-odd multipoles above, `cryospectra` computes the
binned parity-odd trispectrum per bin of $|\mathbf K|$, weighting each quadrilateral by

$$
\omega = \begin{cases}
\hat{\mathbf p}_1 \cdot (\hat{\mathbf p}_2 \times \hat{\mathbf p}_3) & \text{in 3D} \\
\hat{\mathbf p}_1 \times \hat{\mathbf p}_2 & \text{in 2D}
\end{cases} ,
\qquad |\omega| \le 1 ,
$$

with directions in right-handed $x, y, z$, $x$ along the last array axis:

$$
S^{-}_{ab} = \sum_{\square} F_a(\mathbf p_1)\, F_a(\mathbf p_2)\, F_b^*(\mathbf p_3)\, F_b^*(\mathbf p_4)\, \omega ,
$$

$$
\hat T^{-} = \frac{S^{-}_{ab}}{\sqrt{S_{aa}\, S_{bb}}} ,
$$

$$
\hat T^{-}_{c} = \frac{S^{-}_{ab}}{\sqrt{(S_{aa} - D_{aa})(S_{bb} - D_{bb})}} .
$$

This is the parity-odd trispectrum normalized by power, with the TSC's denominators. It is a
normalized polyspectrum, not a shell correlation, and is not guaranteed to stay within $\pm 1$:
the weight takes a leg from each map's pair map, so it is not the cosine of two objects of the same
kind. No parity-odd shell correlation exists at four coefficients: a pair map has two legs, and a
hand needs three directions. Quadrilaterals whose legs pair up have
$\omega = 0$, so the parity-odd sum has no disconnected part. (For a real map, $S^-_{ab}$ is purely
imaginary in 3D and real in 2D; `cryospectra` reports that part, written $S^-$.)

**What it measures.**

- **One map with itself:** $\hat T^-$ is the map's own hand, per $|\mathbf K|$ bin: zero for a
  map that is symmetric under inversion (in 2D, under a mirror), and of opposite sign for its
  mirror image. This is the direct handedness test.
- **Two maps:** mirroring both changes the sign of $\hat T^-$ and leaves the TSC unchanged;
  mirroring only one is a different comparison, not a sign change. It can depend on the order of
  the maps.
- **It needs $k_1 \ne k_2$.** Swapping $\mathbf p_1$ and $\mathbf p_2$ reverses $\omega$ but not
  $F_a(\mathbf p_1) F_a(\mathbf p_2)$, so on two equal shells every quadrilateral cancels its swapped
  partner, and the sum is exactly zero.

`BinnedTrispectrum(grid, ..., parity="both")` adds the parity-odd sum, at about three times the
cost; `estimate_polyspectrum(sums, normalization="power", parity="odd")` reads $\hat T^-$, and
`estimate_polyspectrum(sums, parity="odd")` the parity-odd trispectrum in physical units. The
parity-odd four-point function of galaxies is measured the same way [9, 10].

## Padding

Every statistic here averages products of Fourier coefficients over the configurations in a bin,
and on a grid those configurations are a discrete sample of all orientations. For the FSC that
sample is fine: the product of two coefficients varies slowly within a shell. Products of three or
four coefficients of a compact structure oscillate much faster, and a box that just holds the
structure samples them too coarsely: the values then depend on how the structure is oriented on
the grid.

For a structure and a modified copy, rotated together on the grid, the largest change in value
is:

| Box, relative to the structure | FSC | TSC | Connected TSC |
| --- | --- | --- | --- |
| 1× | 0.007 | 0.11 | 0.24 |
| 2× | 0.004 | 0.14 | 0.19 |
| 3× | 0.001 | 0.015 | 0.015 |

A single map's own bispectrum and trispectrum behave the same way. So **pad maps to about three
times the structure's diameter** before computing the TSC or higher-order spectra. Zero-padding in
real space adds no information; it refines the sampling of frequencies. Pad every map the same way,
and fix the shell width, `cryospectra.FrequencyGrid(shape, grid_spacing=..., shell_width=...)` (in
cycles per voxel), since one-voxel shells get thinner in a larger box. Comparisons among maps of one
ensemble, all in one frame, are consistent with each other even without padding; absolute values,
and comparisons between maps oriented differently, need it.

## The polyspectra in full

The correlations above are built from sums that also give the polyspectra themselves, with
physical units. `cryospectra` computes them for every configuration, in the two standard forms of the
cosmology literature: **binned**, as PolyBin3D [4] and PolySpec [6] do, and in **multipoles**, as
ENCORE [3] does. Below, $N$ is the number of voxels, $\Delta x$ their size and $d$ the dimension.

**Conjugated legs.** For a real map, $F^*(\mathbf p) = F(-\mathbf p)$. So the product
$F(\mathbf p_1) F(\mathbf p_2) F^*(\mathbf p_3) F^*(\mathbf p_4)$ with
$\mathbf p_1 + \mathbf p_2 = \mathbf p_3 + \mathbf p_4$, used by every trispectrum estimator and not
only the TSC, is the cosmology literature's $F(\mathbf k_1) F(\mathbf k_2) F(\mathbf k_3) F(\mathbf k_4)$
with $\mathbf k_1 + \mathbf k_2 + \mathbf k_3 + \mathbf k_4 = 0$, for $\mathbf k_3 = -\mathbf p_3$ and
$\mathbf k_4 = -\mathbf p_4$: the same trispectrum, with legs 3 and 4 pointing the other way, so
that a quadrilateral is two pairs meeting at $\mathbf K$. The bispectrum's
$F^*(\mathbf p_1 + \mathbf p_2)$ is the same choice. Binned values do not depend on it. Values that
depend on leg 3's direction do: a multipole changes sign by $(-1)^{\ell_3}$, and the triple product
$\omega$ changes sign, so the parity-odd trispectrum has the opposite sign of one defined on
$\mathbf k_3$.

**Several maps.** Each leg can take a different map, giving a cross-polyspectrum.
`BinnedBispectrum(grid, k1, k2, k3)(F_1, F_2, F_3)` puts one input on each leg. The trispectrum
estimators take one input (every leg), two (map $a$'s pair map against map $b$'s, the default),
or four, one per leg, $F_1(\mathbf p_1) F_2(\mathbf p_2) F_3^*(\mathbf p_3) F_4^*(\mathbf p_4)$:
inputs $(F_a, F_b, F_b, F_a)$ give the cross TSC's sums. The disconnected parts follow the inputs: with
$C_{ij} = F_i F_j^*$, legs 3 and 4 pairing up with legs 1 and 2 give $C_{13}(\mathbf p_1)
C_{24}(\mathbf p_2)$, or $C_{14}(\mathbf p_1) C_{23}(\mathbf p_2)$ crosswise.

**Binned bispectrum.** Over the $N_\triangle$ triangles with sides in shells $k_1$, $k_2$, $k_3$ [5]:

$$
B(k_1, k_2, k_3) = \frac{\Delta x^{2d}}{N\, N_\triangle}\, \mathrm{Re} \sum_{\triangle} F(\mathbf p_1)\, F(\mathbf p_2)\, F^*(\mathbf p_1 + \mathbf p_2) .
$$

Three side lengths fix a triangle up to rotation, so in 3D this misses no triangle shape.
`BinnedBispectrum(grid, k1, k2, k3)` computes it; `FrequencyGrid.valid_shell_triplets` lists every
triangle once, $k_1 \le k_2 \le k_3$.

**Binned trispectrum.** With $S$ and $D$ the sums over quadrilaterals of the TSC section, for one
map with itself (or two maps), on any configuration, and $N_\square$ the number of quadrilaterals:

$$
T(k_1, k_2, k_3, k_4; |\mathbf K|) = \frac{\Delta x^{3d}}{N}\,\frac{S - D}{N_\square} ,
$$

$$
T^{-} = \frac{\Delta x^{3d}}{N}\, \frac{S^{-}}{N_\square} .
$$

Up to rotation, a quadrilateral has six degrees of freedom: its four sides, its two diagonals, and
the sign of its triple product, its hand [7]. Binning resolves five lengths and adds over the
second diagonal and the hand; the multipoles resolve those. `BinnedTrispectrum(grid, k1, k2, k3, k4)`
computes it; `FrequencyGrid.valid_shell_quadruplets` lists each configuration once, as PolySpec
does.

**Trispectrum multipoles.** For a single map's trispectrum, the minimal complete description fixes
three legs and leaves the fourth free, since $\mathbf p_4 = \mathbf p_1 + \mathbf p_2 - \mathbf p_3$
follows from the others: three lengths and the multipoles of three angles. This is the form used by
ENCORE [3], and the Fourier-space trispectrum is expanded the same way in [8]:

$$
\zeta^{\Lambda}(k_1, k_2, k_3) = \sum_{\mathbf p_1, \mathbf p_2, \mathbf p_3} F(\mathbf p_1)\, F(\mathbf p_2)\, F^*(\mathbf p_3)\, F^*(\mathbf p_4)\, \mathcal P_{\Lambda}(\hat{\mathbf p}_1, \hat{\mathbf p}_2, \hat{\mathbf p}_3) ,
$$

over $\mathbf p_i$ on shell $k_i$, with $\mathbf K = \mathbf p_1 + \mathbf p_2 \neq 0$ and the free leg
$\mathbf p_4 = \mathbf K - \mathbf p_3 \neq 0$.

`MultipoleTrispectrum(grid, k1, k2, k3)` computes it, for $k_1 + k_2 + k_3$ below Nyquist. (Given
two shells, as for the TSC, the fourth leg's shell is fixed too, so that each map contributes a
pair of shells.)
Normalized by power, each map is divided by its own pair map's power over every $\mathbf K$ that
pair map reaches: $\sum_{\mathbf K} |Q_{aa}(\mathbf K)|^2$ for map $a$ on $(k_1, k_2)$, and the same
for map $b$ on $k_3$ and the free leg. The values stay bounded by 1 (Cauchy-Schwarz), and map
$b$'s sum, depending on $k_3$ alone, is computed once per shell.

| | Binned | Multipoles |
| --- | --- | --- |
| Bispectrum | `BinnedBispectrum(grid, k1, k2, k3)`: three lengths | `MultipoleBispectrum(grid, k1, k2)`: two lengths, one angle |
| Trispectrum | `BinnedTrispectrum(grid, k1, k2, k3, k4)`: five lengths | `MultipoleTrispectrum(grid, k1, k2, k3)`: three lengths, three angles |

## Conventions

These matter only when comparing values with other software.

- **Shells** are the FSC's: $1/M$ wide in cycles per voxel, with $M$ the largest dimension of the
  `rfftn` array ($L$ for a box of $L$ voxels per side). Shell $s$ is centred at $(s + 1)/M$, and the
  zero frequency, the map's mean, is in no shell. `FrequencyGrid.shell_centres` gives the centres,
  in inverse ångströms when the grid spacing is in ångströms.
- **Units.** Polyspectra are scaled by the voxel size, so that their values do not depend on the
  box size or sampling: $P$ is in Å³, $B$ in Å⁶ and $T$ in Å⁹ for volumes. (Each is the average
  product of coefficients times $\Delta x^{(n-1)d} / N$, for an $n$-coefficient spectrum in $d$
  dimensions, voxel size $\Delta x$ and $N$ voxels.) Correlations are unitless.
- **Cosmology codes.** The same statistics are standard in cosmology, where `cryospectra`'s binned
  polyspectra match the idealized estimators of PolyBin3D exactly. Its wavenumbers are $2\pi$
  times `cryospectra`'s.

## References

From the cosmology literature:

1. R. N. Cahn and Z. Slepian, "Isotropic N-point basis functions and their properties,"
   J. Phys. A 56, 325204 (2023).
2. O. H. E. Philcox and Z. Slepian, "Efficient computation of N-point correlation functions in D
   dimensions," PNAS 119, e2111366119 (2022).
3. O. H. E. Philcox et al., "ENCORE: an $O(N_g^2)$ estimator for galaxy N-point correlation
   functions," MNRAS (2021).
4. O. H. E. Philcox and T. Flöss, "PolyBin3D: a suite of optimal and efficient power spectrum and
   bispectrum estimators for large-scale structure," arXiv:2404.07249.
5. M. Bucher, B. van Tent and C. S. Carvalho, "Detecting bispectral acoustic oscillations from
   inflation using a new flexible estimator," MNRAS (2010): the binned bispectrum estimator.
6. O. H. E. Philcox, "Optimal estimation of the binned mask-free power spectrum, bispectrum, and
   trispectrum on the full sky: scalar edition," arXiv:2303.08828 (2023): the binned trispectrum
   and its configurations (the PolySpec code).
7. W. R. Coulton, O. H. E. Philcox and F. Villaescusa-Navarro, "Signatures of a parity-violating
   universe," Phys. Rev. D 109, 023531 (2024), arXiv:2306.11782: the trispectrum's six magnitudes
   and the triple product, and why the trispectrum is the lowest-order statistic with a hand.
8. W. Ortolá Leonard and Z. Slepian, "Optimal estimator for the trispectrum amplitude given a model
   in the isotropic basis," arXiv:2612.17301 (2026): the Fourier-space trispectrum in the isotropic
   basis, computed from products of harmonic-filtered fields.
9. O. H. E. Philcox, "Probing parity violation with the four-point correlation function of BOSS
   galaxies," Phys. Rev. D 106, 063501 (2022), arXiv:2206.04227.
10. J. Hou, Z. Slepian and R. N. Cahn, "Measurement of parity-odd modes in the large-scale 4-point
    correlation function of SDSS BOSS DR12 CMASS and LOWZ galaxies," MNRAS 522, 5701 (2023),
    arXiv:2206.03625.

From angular-momentum theory and cosmology (rotating multipoles):

11. D. A. Varshalovich, A. N. Moskalev and V. K. Khersonskii, *Quantum Theory of Angular Momentum*
    (World Scientific, Singapore, 1988), doi:10.1142/0270: coupling, recoupling, and the bipolar and
    tripolar spherical harmonics.
12. A. R. Edmonds, *Angular Momentum in Quantum Mechanics* (Princeton University Press, 1957).
13. J. Ivanic and K. Ruedenberg, "Rotation matrices for real spherical harmonics. Direct
    determination by recursion," J. Phys. Chem. 100, 6342-6347 (1996), doi:10.1021/jp953350u;
    erratum, J. Phys. Chem. A 102, 9099-9100 (1998).
14. M. A. Blanco, M. Flórez and M. Bermejo, "Evaluation of the rotation matrices in the basis of real
    spherical harmonics," J. Mol. Struct. (THEOCHEM) 419, 19-27 (1997),
    doi:10.1016/S0166-1280(97)00185-1.
15. K. Yamamoto, M. Nakamichi, A. Kamino, B. A. Bassett and H. Nishioka, "A measurement of the
    quadrupole power spectrum in the clustering of the 2dF QSO survey," PASJ 58, 93-102 (2006),
    doi:10.1093/pasj/58.1.93.
16. N. S. Sugiyama, S. Saito, F. Beutler and H.-J. Seo, "A complete FFT-based decomposition formalism
    for the redshift-space bispectrum," MNRAS 484, 364-384 (2019), doi:10.1093/mnras/sty3249.

From cryo-EM:

17. Y. Z. Tan, P. R. Baldwin, J. H. Davis, J. R. Williamson, C. S. Potter, B. Carragher and
    D. Lyumkis, "Addressing preferred specimen orientation in single-particle cryo-EM through
    tilting," Nat. Methods 14, 793-796 (2017), doi:10.1038/nmeth.4347: the 3D FSC.
18. S. A. Fromm, T. A. M. Bharat, A. J. Jakobi, W. J. H. Hagen and C. Sachse, "Seeing tobacco
    mosaic virus through direct electron detectors," J. Struct. Biol. 189, 87-97 (2015): the TMV
    structure in the multipoles example.
