# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Multipoles: angular decompositions of polyspectra
#
# A binned polyspectrum fixes the lengths of its legs and averages over everything else: the angles
# between the legs (the configuration's **shape**) and its direction in the map (its
# **orientation**). Multipoles keep that angular information, as the coefficients of an angular
# expansion [1-3]. With enough of them they describe a polyspectrum completely, including its
# anisotropy. We work with images, where the expansions are Fourier series in angles; volumes work
# the same way, with spherical harmonics in place of cosines.

# %%
import cryojax.simulator as cxs
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mmdf
import numpy as np
import pandas as pd

import cryospectra


jax.config.update("jax_enable_x64", True)
SIZE, SPACING = 128, 1.5

atoms = mmdf.read("pdb:4ake", assembly=False)
protein = atoms[(atoms["chain"] == "A") & (atoms["heteroatom_flag"] == "A")]
placed = protein.copy()
placed[["x", "y", "z"]] = placed[["x", "y", "z"]].to_numpy() - placed[
    ["x", "y", "z"]
].to_numpy().mean(0)
potential = cxs.load_tabulated_volume(placed, include_b_factors=True, pdb_options={"center": False})
render = cxs.AutoVolumeRenderFn(shape=(SIZE,) * 3, voxel_size=SPACING)
image = np.asarray(
    cxs.render_voxel_volume(potential, render, output_type=cxs.RealVoxelGridVolume).values
).sum(0)

grid = cryospectra.FrequencyGrid((SIZE, SIZE), grid_spacing=SPACING)
half = np.asarray(grid.shell_indices)  # the library stores half of the Fourier grid
shells = np.array(
    [
        [half[i, j] if j <= SIZE // 2 else half[(-i) % SIZE, (-j) % SIZE] for j in range(SIZE)]
        for i in range(SIZE)
    ]
)
freq = np.fft.fftfreq(SIZE) * SIZE
y, x = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")  # x along columns, y along rows


def wave(qx, qy, phase=0.0):
    """A plane wave with integer wavevector (qx, qy), in cycles per box."""
    return np.cos(2 * np.pi * (qx * x + qy * y) / SIZE + phase)


def angle(i, j):
    """The direction of a Fourier grid point (row i, column j), in the (x, y) convention."""
    return np.arctan2(freq[i], freq[j])


def contributions(img, k1, k2):
    """Every triangle with legs on shells k1 and k2 (the third leg anywhere): its contribution
    F(p1) F(p2) F*(p1 + p2), and the angle between its legs."""
    F = np.fft.fft2(img)
    a, b = np.argwhere(shells == k1), np.argwhere(shells == k2)
    i1, j1, i2, j2 = a[:, None, 0], a[:, None, 1], b[None, :, 0], b[None, :, 1]
    Ki, Kj = (i1 + i2) % SIZE, (j1 + j2) % SIZE
    valid = (shells[Ki, Kj] < grid.n_shells) & ~((Ki == 0) & (Kj == 0))
    value = (F[i1, j1] * F[i2, j2] * np.conj(F[Ki, Kj])).real[valid]
    return np.angle(np.exp(1j * (angle(i1, j1) - angle(i2, j2))))[valid], value


def series(values, theta, scale=1.0):
    """The angular function with these multipoles: the monopole, then cos and sin of each order."""
    out = np.full_like(theta, values[0] * scale)
    for m in range(1, (len(values) - 1) // 2 + 1):
        out = out + np.sqrt(2) * scale * (
            values[2 * m - 1] * np.cos(m * theta) + values[2 * m] * np.sin(m * theta)
        )
    return out


def zoom(img, width=64):
    lo = (img.shape[0] - width) // 2
    return img[lo : lo + width, lo : lo + width]


edges = np.linspace(-np.pi, np.pi, 37)
centres, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
fine = np.linspace(-np.pi, np.pi, 361)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## From triangles to multipoles
#
# In [the introduction](polyspectra.md), the bispectrum of two shells $k_1$ and $k_2$ depended on
# the shell $k_3$ of the third leg. For legs of fixed lengths, the third leg's length fixes the
# angle $\theta$ between them,
#
# $$
# |\mathbf K|^2 = k_1^2 + k_2^2 + 2 k_1 k_2 \cos\theta ,
# $$
#
# so binning by the third leg is binning by angle: the binned bispectrum over every $k_3$ is the
# bispectrum as a function of $\theta$, sampled in bins. Multipoles describe the same function by its
# Fourier coefficients in $\theta$,
#
# $$
# B(k_1, k_2; \theta) = B_0 + \sum_{\ell \ge 1} \sqrt 2 \left[ B^{c}_\ell \cos \ell\theta + B^{s}_\ell \sin \ell\theta \right] ,
# $$
#
# $$
# \begin{aligned}
# B^{c}_\ell &= \left\langle B \,\sqrt 2 \cos \ell\theta \right\rangle , \\
# B^{s}_\ell &= \left\langle B \,\sqrt 2 \sin \ell\theta \right\rangle ,
# \end{aligned}
# $$
#
# the first, the **monopole** $B_0$, being the average over every third leg. For shells 8 and 12 of the
# adenylate kinase image: each triangle's contribution against $\theta$ (gray bars), the binned
# bispectrum with one point per third-leg shell placed at its angle (green), and the multipole series
# up to a few orders (lines). They are two views of the same triangles: bins of the third leg, or
# orders of an expansion in angle.

# %%
theta, value = contributions(image, 8, 12)
histogram = np.histogram(theta, edges, weights=value)[0]
rfft = jnp.fft.rfft2(image)
sums = cryospectra.MultipoleBispectrum(grid, 8, 12, basis=cryospectra.HarmonicBasis(max_l=8))(
    rfft, rfft, rfft
)
values = np.asarray(sums.cross) * SIZE**2  # sums are stored divided by the number of pixels

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(
    np.degrees(centres), histogram, width=np.degrees(width) * 0.9, color="0.85", label="each angle"
)
for order, colour in [(0, "k"), (1, "tab:blue"), (2, "tab:orange"), (8, "tab:red")]:
    label = "binned: the monopole" if order == 0 else f"multipoles up to order {order}"
    ax.plot(
        np.degrees(fine),
        series(values[: 2 * order + 1], fine, width / (2 * np.pi)),
        color=colour,
        label=label,
    )
radii = np.asarray(grid.shell_centres()) * SIZE * SPACING  # shell radii, in grid units
r1, r2 = radii[8], radii[12]
third = np.arange(4, 21)  # the shells the third leg reaches
binned = np.asarray(
    cryospectra.BinnedBispectrum(grid, np.full_like(third, 8), np.full_like(third, 12), third)(
        rfft
    ).cross
)
angle_of = lambda r: np.arccos(np.clip((r**2 - r1**2 - r2**2) / (2 * r1 * r2), -1, 1))  # noqa: E731
span = angle_of(radii[third] - 0.5) - angle_of(radii[third] + 0.5)  # the angles each shell covers
density = binned / (2 * span)  # each shell's triangles split between +theta and -theta
density *= histogram.sum() / np.nansum(binned) * width  # on the bars' scale
centres_deg = np.degrees(angle_of(radii[third]))
ax.plot(
    np.r_[centres_deg, -centres_deg],
    np.r_[density, density],
    "D",
    color="tab:green",
    ms=5,
    label="binned: one point per third-leg shell",
)
ax.set(xlabel="angle between the legs, θ (degrees)", ylabel="sum of contributions")
ax.legend(frameon=False, fontsize=8, ncol=2)
plt.tight_layout()

# %% [markdown]
# ## Each coefficient across scales
#
# In [the introduction](polyspectra.md), the bicoherence was shown over $(k_1, k_2)$ for one
# third-leg shell. The multipoles summarize every third leg at once: one map per order. For the
# protein, normalized by its own power, the first four orders over every pair of shells. The
# monopole says how strongly detail on two shells combines at all; the higher orders say with which
# triangle shapes: odd orders change sign between acute and obtuse angles, even orders separate
# near-flat triangles from near-perpendicular ones.

# %%
axis_shells = np.arange(3, 21)
first, second = (a.ravel() for a in np.meshgrid(axis_shells, axis_shells, indexing="ij"))
keep = first <= second
sums = cryospectra.MultipoleBispectrum(
    grid, first[keep], second[keep], basis=cryospectra.HarmonicBasis(max_l=3)
)(rfft, rfft, rfft)
normalized = np.asarray(cryospectra.estimate_polyspectrum(sums, normalization="power"))
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (order, column) in zip(axs, [(0, 0), (1, 1), (2, 3), (3, 5)]):
    table = np.full(first.shape, np.nan)
    table[keep] = normalized[:, column]
    shown = ax.imshow(
        table.reshape(len(axis_shells), -1).T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5,
        extent=(
            axis_shells[0] - 0.5,
            axis_shells[-1] + 0.5,
            axis_shells[0] - 0.5,
            axis_shells[-1] + 0.5,
        ),
    )
    ax.set(
        xlabel="shell k1",
        ylabel="shell k2" if order == 0 else None,
        title="monopole (the binned average)" if order == 0 else f"order {order}: cos {order}θ",
    )
fig.colorbar(shown, ax=axs, fraction=0.015, label="normalized coefficient")

# %% [markdown]
# ## Anisotropy: the power spectrum by direction
#
# The angle between legs does not change when the image is rotated: it describes shapes.
# **Anisotropy** is about direction, and it is simplest in the power spectrum, with one leg. On a
# shell, the power as a function of the direction $\varphi$ of its wavevector expands in the same
# way:
#
# $$
# P(k, \varphi) = P_0(k) + \sum_{m \ge 1} \sqrt 2 \left[ P^{c}_m(k) \cos m\varphi + P^{s}_m(k) \sin m\varphi \right] .
# $$
#
# The $m = 2$ pair is a **quadrupole**: its amplitude says how strongly the power depends on
# direction, and its phase gives the direction,
# $\varphi = \tfrac12 \operatorname{atan2}(P^{s}_2, P^{c}_2)$.
#
# A helical filament is strongly anisotropic. Here, tobacco mosaic virus (TMV), built from the
# helical assembly of its cryo-EM structure [18] (49 coat-protein subunits per 69 Å repeat),
# extended through the box and drawn at one point per residue (its $\mathrm{C}_\alpha$ atoms),
# which is detailed enough for the scales used here. Turned in the image by 0°, 35° and 70°, the
# quadrupole, pooled over shells, recovers the filament's axis each time.

# %%
helix = mmdf.read("pdb:4udv", assembly=True)  # TMV: 49 subunits, one 69 A helical repeat
calpha = helix[helix["atom"] == "CA"]
REPEAT, TMV_SIZE = 69.0, 128
TMV_SPACING = 4 * REPEAT / TMV_SIZE  # four repeats across the box
filament = pd.concat([calpha.assign(z=calpha["z"] + n * REPEAT) for n in range(-6, 7)])
filament[["x", "y", "z"]] = filament[["x", "y", "z"]].to_numpy() - [0.0, 0.0, filament["z"].mean()]
tmv_render = cxs.AutoVolumeRenderFn(shape=(TMV_SIZE,) * 3, voxel_size=TMV_SPACING)


def filament_view(degrees):
    """The filament turned by `degrees` in the image plane, then projected (axis upright at 0)."""
    t = np.radians(degrees)
    turned = filament.copy()
    x, z = filament["x"].to_numpy(), filament["z"].to_numpy()
    turned["x"], turned["z"] = np.sin(t) * z + np.cos(t) * x, np.cos(t) * z - np.sin(t) * x
    half = TMV_SIZE * TMV_SPACING / 2
    turned = turned[(turned["x"].abs() < half) & (turned["z"].abs() < half)]  # what the box holds
    potential = cxs.load_tabulated_volume(
        turned, include_b_factors=True, pdb_options={"center": False}
    )
    volume = cxs.render_voxel_volume(potential, tmv_render, output_type=cxs.RealVoxelGridVolume)
    return np.asarray(volume.values).sum(1)  # rows: z; columns: x


tmv_grid = cryospectra.FrequencyGrid((TMV_SIZE, TMV_SIZE), grid_spacing=TMV_SPACING)
M = 24
tmv_power = cryospectra.MultipolePowerspectrum(
    tmv_grid, cryospectra.HarmonicBasis(max_l=M, max_L=M)
)
tmv_names = tmv_power.multipole_names
tmv_k = np.asarray(tmv_grid.shell_centres())
well_sampled = (np.arange(tmv_grid.n_shells) >= 20) & (tmv_k < 0.22)  # well-sampled shells

views, multipoles = {}, {}
fig, axs = plt.subplots(1, 3, figsize=(11, 4))
for ax, degrees in zip(axs, (0, 35, 70)):
    views[degrees] = filament_view(degrees)
    multipoles[degrees] = np.asarray(
        cryospectra.deconvolve(
            tmv_power(jnp.fft.rfft2(views[degrees])), cryospectra.GridDeconvolution()
        ).cross
    )
    v = multipoles[degrees][well_sampled]
    c2, s2 = (
        np.nansum(v[:, tmv_names.index("m=(2,) cos")]),
        np.nansum(v[:, tmv_names.index("m=(2,) sin")]),
    )
    measured = np.degrees(0.5 * np.arctan2(s2, c2))  # in the (x, y) convention: x columns, y rows
    measured = (measured + 45) % 180 - 45  # directions repeat every 180°: show -45 to 135
    ax.imshow(views[degrees], cmap="gray_r", origin="lower")
    centre, length = TMV_SIZE / 2, TMV_SIZE / 3
    for d, style in ((measured, "-"), (90 - degrees, ":")):
        dx, dy = length * np.cos(np.radians(d)), length * np.sin(np.radians(d))
        ax.plot(
            [centre - dx, centre + dx], [centre - dy, centre + dy], style, color="tab:red", lw=2
        )
    ax.set_title(
        f"turned {degrees}°: axis at {90 - degrees}°, quadrupole {measured:.0f}°", fontsize=9
    )
    ax.axis("off")
plt.tight_layout()

# %% [markdown]
# ## Anisotropy revealed
#
# Blur the protein image along one axis, as missing views blur a map in cryo-EM (preferred
# orientation), and compare it with the original through the FSC's multipoles: the cross power
# resolved by direction, normalized by the maps' power. Blurred along x or along y, the
# **monopole** (the binned FSC) is nearly the same: binning cannot tell where the information is
# missing. The **quadrupole** is large at every resolution, and its direction is that of the best
# agreement, the axis the blur spared: 90° (y) for the blur along x, 0° (x) for the blur along y.
# This is a harmonic counterpart of the 3D FSC, which measures resolution over cones of directions
# [17].

# %%
kx, ky = np.meshgrid(np.fft.rfftfreq(SIZE), np.fft.fftfreq(SIZE))
blurred = {
    "blurred along x": np.fft.irfft2(np.fft.rfft2(image) * np.exp(-600 * kx**2), s=image.shape),
    "blurred along y": np.fft.irfft2(np.fft.rfft2(image) * np.exp(-600 * ky**2), s=image.shape),
}

# %% tags=["show-code"]
basis = cryospectra.HarmonicBasis(max_l=4, max_L=4)  # one leg: its degrees are orientations
fsc_by_direction = cryospectra.MultipoleFSC(grid, basis)
directional = {  # every multipole, normalized by the maps' power: the FSC by direction
    name: np.asarray(
        cryospectra.estimate_polyspectrum(
            cryospectra.deconvolve(
                fsc_by_direction(rfft, jnp.fft.rfft2(img)), cryospectra.GridDeconvolution()
            ),
            normalization="power",
        )
    )
    for name, img in blurred.items()
}

# %%
names = fsc_by_direction.multipole_names
cosine, sine = names.index("m=(2,) cos"), names.index("m=(2,) sin")
k = np.asarray(grid.shell_centres())
group = 3  # average groups of neighbouring shells
end = int(np.searchsorted(k, 0.2))
use = np.arange(2, 2 + (end - 2) // group * group)  # whole groups only
k_mean = k[use].reshape(-1, group).mean(1)
colours = {"blurred along x": "tab:blue", "blurred along y": "tab:orange"}

fig = plt.figure(figsize=(12, 7.2))
top = fig.add_gridspec(1, 3, left=0.04, right=0.96, top=0.95, bottom=0.6, wspace=0.05)
for n, (title, img, arrow) in enumerate(
    [
        ("original", image, None),
        ("blurred along x", blurred["blurred along x"], (1, 0)),
        ("blurred along y", blurred["blurred along y"], (0, 1)),
    ]
):
    ax = fig.add_subplot(top[n])
    ax.imshow(zoom(img, 72), cmap="gray_r")
    if arrow:
        ax.annotate(
            "",
            xy=(36 + 14 * arrow[0], 66 - 14 * arrow[1]),
            xytext=(36 - 14 * arrow[0], 66 + 14 * arrow[1])
            if arrow[1]
            else (36 - 14 * arrow[0], 66),
            arrowprops=dict(arrowstyle="<->", color=colours[title], lw=2),
        )
    ax.set_title(title, fontsize=10, color=colours.get(title, "k"))
    ax.axis("off")
bottom = fig.add_gridspec(1, 3, left=0.07, right=0.97, top=0.48, bottom=0.09, wspace=0.32)
axs = [fig.add_subplot(bottom[n]) for n in range(3)]
for title, values in directional.items():
    mean = lambda column: np.nanmean(column[use].reshape(-1, group), axis=1)  # noqa: E731
    cos2, sin2 = mean(values[:, cosine]), mean(values[:, sine])
    direction = (np.degrees(0.5 * np.arctan2(sin2, cos2)) + 45) % 180 - 45
    axs[0].plot(k_mean, mean(values[:, 0]), "o-", ms=3, color=colours[title], label=title)
    axs[1].plot(k_mean, np.hypot(cos2, sin2), "o-", ms=3, color=colours[title])
    axs[2].plot(k_mean, direction, "o", ms=4, color=colours[title])
for d, label in ((0, "x (0°)"), (90, "y (90°)")):
    axs[2].axhline(d, color="0.8", lw=1, zorder=0)
    axs[2].text(0.198, d + 4, label, ha="right", fontsize=8, color="0.4")
axs[0].set(
    xlabel="spatial frequency (1/Å)",
    ylabel="FSC with the original",
    title="monopole: the FSC",
    ylim=(0, 1.05),
)
axs[0].legend(frameon=False, fontsize=8)
axs[1].set(
    xlabel="spatial frequency (1/Å)",
    ylabel="amplitude",
    title="quadrupole: how anisotropic",
    ylim=(0, None),
)
axs[2].set(
    xlabel="spatial frequency (1/Å)",
    ylabel="direction of best agreement",
    title="quadrupole: which direction",
    ylim=(-45, 135),
    yticks=[-45, 0, 45, 90, 135],
)

# %% [markdown]
# ## The general idea: functions of the legs' directions
#
# Everything above is one idea, applied in two dimensions. A polyspectrum, before binning, is a
# function of its legs' wavevectors; binning keeps their lengths (the shells) and averages over their
# directions. Multipoles expand the dependence on directions in a basis of functions of them, and keep
# the coefficients. In 2D a direction is one angle, and the functions are cosines and sines. In 3D a
# direction is a point on the sphere, and the functions are the spherical harmonics $Y_{\ell m}$, with
# degree $\ell$ and $2\ell + 1$ functions per degree [11]:
#
# **The power spectrum** (one leg) on a shell:
#
# $$
# P(k, \hat{\mathbf p}) = \sum_{\ell m} P_{\ell m}(k)\, Y_{\ell m}(\hat{\mathbf p}) .
# $$
#
# These are all orientational: rotating the map mixes the $2\ell + 1$ coefficients of each degree.
#
# **The bispectrum** (two legs). Its dependence on the angle between the legs is a Legendre
# series,
#
# $$
# B(k_1, k_2; \hat{\mathbf p}_1 \cdot \hat{\mathbf p}_2) = \sum_\ell B_\ell(k_1, k_2)\, \sqrt{2\ell + 1}\,
# P_\ell(\hat{\mathbf p}_1 \cdot \hat{\mathbf p}_2) ,
# $$
#
# the **isotropic** multipoles, which do not change when the map is rotated. Its full dependence on
# both directions couples the legs' harmonics to a total degree $L$, the **rotation degree**:
#
# $$
# \big\{ Y_{\ell_1}(\hat{\mathbf p}_1) \otimes Y_{\ell_2}(\hat{\mathbf p}_2) \big\}_{L M}
# = \sum_{m_1 m_2} \langle \ell_1 m_1 \ell_2 m_2 | L M \rangle\, Y_{\ell_1 m_1}(\hat{\mathbf p}_1)\, Y_{\ell_2 m_2}(\hat{\mathbf p}_2) ,
# $$
#
# with Clebsch–Gordan coefficients $\langle \cdot | \cdot \rangle$. $L = 0$ gives the isotropic
# multipoles; $L > 0$ the **rotating** ones, whose $2L + 1$ functions turn into each other under a
# rotation, as cosmology's anisotropic multipoles do about a line of sight [15, 16].
#
# **The trispectrum** (three independent legs, the fourth fixed by
# $\mathbf p_4 = \mathbf K - \mathbf p_3$) couples three legs' harmonics, first legs 1 and 2, then
# leg 3. With $L = 0$ these are the isotropic basis functions of Cahn and Slepian [1], functions of
# the quadrilateral's shape alone.
#
# The same decomposition applies at every order: the power spectrum's anisotropy, above, is one
# leg's harmonics; the bispectrum's and trispectrum's are their legs' harmonics coupled to a
# rotation degree $L > 0$. Isotropic and anisotropic multipoles are one basis, $L = 0$ for shapes
# and $L > 0$ for orientations, whose first coefficient is the binned polyspectrum. They are
# computed by the **same FFT-based estimators** as the binned polyspectra: each leg's band-passed
# map is weighted by a harmonic before the maps are multiplied, so resolving the angles costs a few
# more FFTs per configuration. The expansion is **complete**: with every degree up to a limit, the
# coefficients describe the angular dependence to that resolution in angle. A rotation of the map
# mixes coefficients only within each rotation degree, by a known matrix, which
# `rotate_multipoles` applies. In `cryospectra`, a `HarmonicBasis` chooses the degrees: `max_l` for
# the legs, `max_L` for the rotation degree. In 3D, for the bispectrum:

# %% tags=["show-code"]
grid_3d = cryospectra.FrequencyGrid((32, 32, 32))
estimator = cryospectra.MultipoleBispectrum(
    grid_3d, 3, 4, basis=cryospectra.HarmonicBasis(max_l=2, max_L=2)
)
names = estimator.multipole_names
print(len(names), "multipoles, for example:", ", ".join(names[:4]), "...", ", ".join(names[-2:]))
print("isotropic (L = 0):", [n for n in names if "L=" not in n])

# %% [markdown]
# ## References
#
# 1. R. N. Cahn and Z. Slepian, "Isotropic N-point basis functions and their properties,"
#    J. Phys. A 56, 325204 (2023).
# 2. O. H. E. Philcox and Z. Slepian, "Efficient computation of N-point correlation functions in D
#    dimensions," PNAS 119, e2111366119 (2022).
# 3. O. H. E. Philcox et al., "ENCORE: an $O(N_g^2)$ estimator for galaxy N-point correlation
#    functions," MNRAS (2021).
# 11. D. A. Varshalovich, A. N. Moskalev and V. K. Khersonskii, *Quantum Theory of Angular Momentum*
#     (World Scientific, 1988), doi:10.1142/0270.
# 15. K. Yamamoto et al., "A measurement of the quadrupole power spectrum in the clustering of the 2dF
#     QSO survey," PASJ 58, 93-102 (2006), doi:10.1093/pasj/58.1.93.
# 16. N. S. Sugiyama, S. Saito, F. Beutler and H.-J. Seo, "A complete FFT-based decomposition formalism
#     for the redshift-space bispectrum," MNRAS 484, 364-384 (2019), doi:10.1093/mnras/sty3249.
# 17. Y. Z. Tan et al., "Addressing preferred specimen orientation in single-particle cryo-EM through
#     tilting," Nat. Methods 14, 793-796 (2017), doi:10.1038/nmeth.4347.
#
# 18. S. A. Fromm, T. A. M. Bharat, A. J. Jakobi, W. J. H. Hagen and C. Sachse, "Seeing tobacco
#     mosaic virus through direct electron detectors," J. Struct. Biol. 189, 87-97 (2015).
#
# Numbers follow the [reference list](../statistics.md#references) of The statistics.
