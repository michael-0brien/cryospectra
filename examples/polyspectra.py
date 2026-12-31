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
# # Polyspectra and higher-order shell correlations
#
# The power spectrum and the FSC compare Fourier coefficients one shell at a time. This notebook
# shows what that leaves out, and how polyspectra and the trispectral shell correlation (TSC) capture
# it, with a projection image of adenylate kinase. Everything here works on volumes unchanged; images
# are easier to look at.

# %%
import cryojax.simulator as cxs
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mmdf
import numpy as np

import cryospectra


jax.config.update("jax_enable_x64", True)
SIZE, SPACING = 128, 1.5  # pixels, and angstroms per pixel: a box three times the protein

atoms = mmdf.read("pdb:4ake", assembly=False)  # fetched from the PDB, then cached
protein = atoms[(atoms["chain"] == "A") & (atoms["heteroatom_flag"] == "A")]  # no waters
centre = protein[["x", "y", "z"]].to_numpy().mean(0)


def project(structure):
    """A projection image: the structure's scattering potential, summed along one axis."""
    placed = structure.copy()
    placed[["x", "y", "z"]] = placed[["x", "y", "z"]].to_numpy() - centre
    potential = cxs.load_tabulated_volume(
        placed, include_b_factors=True, pdb_options={"center": False}
    )
    render = cxs.AutoVolumeRenderFn(shape=(SIZE,) * 3, voxel_size=SPACING)
    volume = cxs.render_voxel_volume(potential, render, output_type=cxs.RealVoxelGridVolume)
    return np.asarray(volume.values).sum(0)


def close_lid(structure, degrees):
    """The LID domain (residues 122-159) turned rigidly about the axis through its hinge residues."""
    ca = structure[structure["atom"] == "CA"].set_index("residue_id")[["x", "y", "z"]]
    start, end = ca.loc[122].to_numpy(), ca.loc[159].to_numpy()
    u = (end - start) / np.linalg.norm(end - start)
    t = np.radians(degrees)
    cross = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    rotation = np.eye(3) + np.sin(t) * cross + (1 - np.cos(t)) * cross @ cross
    moved = structure.copy()
    lid = moved["residue_id"].between(122, 159)
    moved.loc[lid, ["x", "y", "z"]] = (
        moved.loc[lid, ["x", "y", "z"]].to_numpy() - start
    ) @ rotation.T + start
    return moved


image = project(protein)


def zoom(x, width=64):
    """The central part of an image, for display: the box is three times the protein."""
    lo = (x.shape[0] - width) // 2
    return x[lo : lo + width, lo : lo + width]


grid = cryospectra.FrequencyGrid((SIZE, SIZE), grid_spacing=SPACING)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## Same power, different image
#
# Keep every Fourier coefficient's amplitude and draw its phase at random: the power spectrum does not
# change at all, yet the image does. The power spectrum (and so the FSC's normalization) records how
# much detail there is at each resolution, not how that detail is arranged.

# %%
F = np.fft.rfft2(image)
noise_phases = np.angle(np.fft.rfft2(np.random.default_rng(0).standard_normal(image.shape)))
scrambled = np.fft.irfft2(np.abs(F) * np.exp(1j * noise_phases), s=image.shape)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.5]})
for ax, (title, x) in zip(
    axs, [("projection image", image), ("random phases, same amplitudes", scrambled)]
):
    ax.imshow(zoom(x), cmap="gray_r")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
k = np.asarray(grid.shell_centres())
for x, style, label in [(image, "-", "image"), (scrambled, "--", "random phases")]:
    axs[2].semilogy(
        k, np.asarray(cryospectra.powerspectrum(jnp.fft.rfft2(x), grid)), style, label=label
    )
axs[2].set(xlabel="spatial frequency (1/Å)", ylabel="power spectrum")
axs[2].legend(frameon=False)
plt.tight_layout()

# %% [markdown]
# ## Shells and the pair map
#
# A shell is the ring of Fourier coefficients at one resolution; keeping only that ring gives a
# band-passed image, the image's detail at that scale,
#
# $$
# f_k(\mathbf x) = \mathcal F^{-1}\big[F\, \mathbb 1_k\big](\mathbf x) ,
# $$
#
# with $\mathbb 1_k$ one on shell $k$ and zero elsewhere. Multiplying two band-passed images gives a
# **pair map**, $q(\mathbf x) = f_{k_1}(\mathbf x)\, f_{k_2}(\mathbf x)$: where detail at the two
# resolutions occurs together. By the convolution theorem, its Fourier transform adds up the products
# of every two coefficients whose wavevectors sum to $\mathbf K$ (up to a constant factor),
#
# $$
# Q(\mathbf K) = \sum_{\substack{\mathbf p_1 \in k_1,\ \mathbf p_2 \in k_2\\ \mathbf p_1 + \mathbf p_2 = \mathbf K}} F(\mathbf p_1)\, F(\mathbf p_2) .
# $$
#
# For the protein, the pair map is concentrated where the protein is; with random phases the bands
# are unrelated, and their product is spread across the box. Here, shells 8 and 12 of this grid,
# detail around 24 Å and 16 Å.

# %%
K1, K2 = 8, 12
shells = np.asarray(grid.shell_indices)


def band(x, shell):
    return np.fft.irfft2(np.where(shells == shell, np.fft.rfft2(x), 0), s=x.shape)


fig, axs = plt.subplots(2, 3, figsize=(10, 6.6))
for row, (name, x) in enumerate([("protein", image), ("random phases", scrambled)]):
    for ax, (title, panel) in zip(
        axs[row],
        [
            (f"shell {K1}", band(x, K1)),
            (f"shell {K2}", band(x, K2)),
            ("pair map: their product", band(x, K1) * band(x, K2)),
        ],
    ):
        ax.imshow(zoom(panel, 80), cmap="RdBu_r")
        ax.set_title(f"{name}: {title}", fontsize=9)
        ax.axis("off")
plt.tight_layout()

# %% [markdown]
# ## Triangles and quadrilaterals
#
# The power spectrum averages one product per wavevector over a shell. The higher polyspectra average
# products of three and four coefficients whose wavevectors close: a **triangle**
# $\mathbf p_1 + \mathbf p_2 = \mathbf p_3$ for the **bispectrum**, and a **quadrilateral**
# $\mathbf p_1 + \mathbf p_2 = \mathbf p_3 + \mathbf p_4 = \mathbf K$ for the **trispectrum**, each leg
# on a given shell. Up to constant factors (given exactly in [The statistics](../statistics.md)), the
# binned polyspectra [4-6] are
#
# $$
# P(k) = \frac{1}{N_k} \sum_{\mathbf p \in k} |F(\mathbf p)|^2 ,
# $$
#
# $$
# B(k_1, k_2, k_3) = \frac{1}{N_\triangle} \operatorname{Re} \sum_{\triangle} F(\mathbf p_1)\, F(\mathbf p_2)\, F^*(\mathbf p_1 + \mathbf p_2) ,
# $$
#
# $$
# T(k_1, k_2, k_3, k_4; |\mathbf K|) = \frac{1}{N_\square} \operatorname{Re} \sum_{\square} F(\mathbf p_1)\, F(\mathbf p_2)\, F^*(\mathbf p_3)\, F^*(\mathbf p_4) ,
# $$
#
# with $N$ the number of modes, triangles or quadrilaterals. The pair map makes them cheap: grouping
# the first two legs, $B = \operatorname{Re} \sum_{\mathbf K \in k_3} Q(\mathbf K)\, F^*(\mathbf K) / N_\triangle$
# and $T = \operatorname{Re} \sum_{\mathbf K} Q_{12}(\mathbf K)\, Q_{34}^*(\mathbf K) / N_\square$, sums over
# pair maps rather than over every triangle or quadrilateral.

# %%
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
p1, p2 = np.array([7.0, 4.0]), np.array([-1.5, 11.9])
p3 = np.array([4.5, 6.9])
p4 = p1 + p2 - p3
for ax, title in zip(axs, ["bispectrum: a triangle", "trispectrum: a quadrilateral"]):
    for shell, colour in [(K1, "tab:cyan"), (K2, "tab:green")]:
        ax.add_patch(plt.Circle((0, 0), shell, fill=False, color=colour, lw=1, ls="--"))
    arrow = dict(arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=p1, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2, color="tab:cyan"))
    ax.annotate(
        "", xy=p1 + p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=2, color="tab:green")
    )
    ax.annotate("", xy=p1 + p2, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2, color="k"))
    ax.text(*(p1 / 2 + [0.6, -1.2]), r"$\mathbf{p}_1$", color="tab:cyan", fontsize=12)
    ax.text(*(p1 + p2 / 2 + [0.6, 0]), r"$\mathbf{p}_2$", color="tab:green", fontsize=12)
    ax.text(*((p1 + p2) / 2 + [-3.5, 0.5]), r"$\mathbf{K}$", fontsize=12)
    ax.set(xlim=(-14, 14), ylim=(-14, 18), aspect="equal", title=title)
    ax.axis("off")
axs[1].annotate(
    "", xy=p3, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2, color="tab:orange")
)
axs[1].annotate("", xy=p1 + p2, xytext=p3, arrowprops=dict(arrowstyle="->", lw=2, color="tab:red"))
axs[1].text(*(p3 / 2 + [0.8, -0.6]), r"$\mathbf{p}_3$", color="tab:orange", fontsize=12)
axs[1].text(*(p3 + p4 / 2 + [-2.4, 0.2]), r"$\mathbf{p}_4$", color="tab:red", fontsize=12)
plt.tight_layout()

# %% [markdown]
# ## The bispectrum and trispectrum of the image
#
# For each set of shells, the polyspectra average the products of coefficients over every triangle or
# quadrilateral. Normalized by the image's own power, the **bispectrum** (here for triangles closing on
# shell 12) is the *bicoherence*, how strongly detail on shells $k_1$ and $k_2$ combines into detail
# on shell 12:
#
# $$
# b(k_1, k_2, k_3) = \frac{\operatorname{Re} \sum_{\mathbf K} Q(\mathbf K)\, F^*(\mathbf K)}{\sqrt{\sum_{\mathbf K} |Q(\mathbf K)|^2 \sum_{\mathbf K} |F(\mathbf K)|^2}} ,
# $$
#
# over the $\mathbf K$ on shell $k_3$ that the pair map reaches; it is at most 1. For the
# **trispectrum**, the telling part is the **connected** share, $(S - D)/S$: of each pair of shells'
# four-point sum $S = \sum_{\mathbf K} |Q(\mathbf K)|^2$, the part that the power spectrum does not
# already fix, $D$ being the sum over the quadrilaterals whose legs simply pair up
# (`cryospectra.connected_fraction` computes it). Random phases have
# the same power spectrum, but neither: their triangles and quadrilaterals add up to nearly nothing.

# %%
shells_axis = np.arange(2, 21)
k1s, k2s = (a.ravel() for a in np.meshgrid(shells_axis, shells_axis, indexing="ij"))
upper = k1s < k2s  # each pair of shells once
fig, axs = plt.subplots(2, 2, figsize=(9, 8))
for col, (name, x) in enumerate([("protein", image), ("random phases", scrambled)]):
    r = jnp.fft.rfft2(x)
    bicoherence = np.asarray(
        cryospectra.estimate_polyspectrum(
            cryospectra.BinnedBispectrum(grid, k1s, k2s, np.full_like(k1s, 12))(r),
            normalization="power",
        )
    )
    sums = cryospectra.BinnedTrispectrum(grid, k1s[upper], k2s[upper])(r).sum_wavevector_bins()
    share = np.full(k1s.shape, np.nan)
    share[upper] = np.asarray(cryospectra.connected_fraction(sums))[..., 0]
    for row, (values, title, limits) in enumerate(
        [
            (bicoherence, "bispectrum: bicoherence, k3 = 12", (-0.4, 0.4)),
            (share, "trispectrum: connected share", (-1.0, 1.0)),
        ]
    ):
        shown = axs[row, col].imshow(
            values.reshape(len(shells_axis), -1).T,
            origin="lower",
            cmap="RdBu_r",
            vmin=limits[0],
            vmax=limits[1],
            extent=(1.5, 20.5, 1.5, 20.5),
        )
        axs[row, col].set(xlabel="shell k1", ylabel="shell k2", title=f"{name}: {title}")
        fig.colorbar(shown, ax=axs[row, col], fraction=0.046)
plt.tight_layout()

# %% [markdown]
# ## The TSC: pair maps compared, scale by scale
#
# The FSC correlates two maps' coefficients shell by shell,
#
# $$
# \mathrm{FSC}(k) = \frac{\operatorname{Re} \sum_{\mathbf p \in k} F_a(\mathbf p)\, F_b^*(\mathbf p)}
# {\sqrt{\sum_{\mathbf p \in k} |F_a|^2 \,\sum_{\mathbf p \in k} |F_b|^2}} .
# $$
#
# The **TSC** does the same with the two maps' pair maps, $Q_{aa}$ for map $a$ and $Q_{bb}$ for
# map $b$ (each defined above), bin by bin of $|\mathbf K|$:
#
# $$
# \mathrm{TSC}(k_1, k_2; |\mathbf K|) = \frac{\operatorname{Re} S_{ab}}{\sqrt{S_{aa}\, S_{bb}}} ,
# $$
#
# $$
# S_{xy} = \sum_{\mathbf K \in \text{bin}} Q_{xx}(\mathbf K)\, Q^*_{yy}(\mathbf K) ,
# $$
#
# with $x, y \in \{a, b\}$. It asks whether detail at two resolutions combines the same way in both
# maps. Below, the pair maps of shells 8 and 12 for the open structure and with the LID domain turned
# by 25°, and the TSC between the open structure and each turned one, as the turn grows: the more the
# structures differ, the lower the agreement, at every scale of comparison.

# %%
rA = jnp.fft.rfft2(image)
turned = {angle: project(close_lid(protein, angle)) for angle in (7, 14, 25)}
estimator = cryospectra.BinnedTrispectrum(grid, K1, K2)
K = np.asarray(estimator(rA, rA).wavevector_bins) - 0.5 / (SIZE * SPACING)  # bin centres
reached = np.isfinite(np.asarray(cryospectra.correlate_shells(estimator(rA, rA))))

fig = plt.figure(figsize=(12, 3.8))
for n, (title, x) in enumerate([("open", image), ("LID turned 25°", turned[25])]):
    ax = fig.add_axes([0.01 + 0.19 * n, 0.1, 0.17, 0.75])
    ax.imshow(zoom(band(x, K1) * band(x, K2), 80), cmap="RdBu_r")
    ax.set_title(f"{title}: pair map", fontsize=9)
    ax.axis("off")
ax = fig.add_axes([0.45, 0.16, 0.38, 0.72])
comparisons = (
    [("identical", image)]
    + [(f"LID turned {a}°", x) for a, x in turned.items()]
    + [("random phases", scrambled)]
)
for (label, x), colour in zip(comparisons, ["0.6", "tab:blue", "tab:purple", "tab:red", "k"]):
    values = np.asarray(cryospectra.correlate_shells(estimator(rA, jnp.fft.rfft2(x))))
    ax.plot(K[reached], values[reached], "o-", ms=3, color=colour, label=label)
ax.set(
    xlabel="|K| (1/Å)",
    ylabel="TSC",
    ylim=(-0.3, 1.05),
    title=f"TSC of shells {K1} and {K2}, against the open structure",
)
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))

# %% [markdown]
# A pair map can also take a leg from each map: the **cross TSC** compares $Q_{ab}$ with $Q_{ba}$
# (`pairing="cross"`), asking whether combining the two maps' detail gives the same result whichever
# map supplies which resolution. Like the TSC, it is 1 for identical maps and unchanged when the maps
# are swapped or scaled.

# %% [markdown]
# ## Noise
#
# Add independent noise to two copies of the same image. The FSC falls as the noise grows, because
# noise adds to each image's power but not to their shared signal, and the TSC falls with it. The
# **connected** TSC removes the part of the four-point sums that the power spectra already fix: the
# quadrilaterals whose legs simply pair up ($\mathbf p_3, \mathbf p_4$ equal to $\mathbf p_1,
# \mathbf p_2$ in either order), whose sums are products of power spectra,
#
# $$
# \mathrm{TSC}_c = \frac{\operatorname{Re}\,(S_{ab} - D_{ab})}{\sqrt{(S_{aa} - D_{aa})(S_{bb} - D_{bb})}} ,
# $$
#
# with $S_{xy}$ the sums in the TSC above and $D_{xy}$ their disconnected parts. The noise's
# contribution goes with them: the connected TSC stays near 1, only noisier. Each value here is
# pooled (`pool_correlation`): sums added over every shell (FSC), or every pair of shells and
# $|\mathbf K|$ bin (TSC), before the ratio, which keeps the connected TSC stable where single bins
# have little connected signal.

# %%
rng = np.random.default_rng(1)
levels = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
first, second = (a.ravel() for a in np.meshgrid(np.arange(4, 17), np.arange(4, 17), indexing="ij"))
first, second = first[first < second], second[first < second]  # every pair of shells from 4 to 16
estimator = cryospectra.BinnedTrispectrum(grid, first, second)
results = {"FSC": [], "TSC": [], "connected TSC": []}
for level in levels:
    draws = {name: [] for name in results}
    for _ in range(3):
        a, b = (
            jnp.fft.rfft2(image + level * image.std() * rng.standard_normal(image.shape))
            for _ in range(2)
        )
        draws["FSC"].append(
            float(cryospectra.pool_correlation(cryospectra.BinnedPowerspectrum(grid)(a, b)))
        )
        sums = estimator(a, b)
        draws["TSC"].append(float(cryospectra.pool_correlation(sums)))
        draws["connected TSC"].append(float(cryospectra.pool_correlation(sums, connected=True)))
    for name in results:
        results[name].append(draws[name])

fig, ax = plt.subplots(figsize=(7, 3.8))
for (name, values), colour in zip(results.items(), ["tab:blue", "tab:purple", "tab:red"]):
    values = np.asarray(values)
    ax.plot(levels, values, "o", color=colour, alpha=0.4, ms=4)
    ax.plot(levels, values.mean(1), "-", color=colour, label=name)
ax.set(
    xscale="symlog",
    xlabel="noise in each image (× the image's standard deviation)",
    ylabel="correlation, pooled",
    ylim=(-0.05, 1.15),
)
ax.set_xticks(levels, [f"{level:g}" for level in levels])  # the noise levels used
ax.legend(frameon=False)
plt.tight_layout()

# %% [markdown]
# Every statistic in this notebook comes from an estimator's sums, computed with FFTs as in the
# binned polyspectrum estimators of cosmology [4-6], and read either as shell correlations
# (`correlate_shells`) or as polyspectra (`estimate_polyspectrum`); see
# [Reading and combining sums](../api/readers.md).
#
# ## References
#
# 4. O. H. E. Philcox and T. Flöss, "PolyBin3D: a suite of optimal and efficient power spectrum and
#    bispectrum estimators for large-scale structure," arXiv:2404.07249.
# 5. M. Bucher, B. van Tent and C. S. Carvalho, "Detecting bispectral acoustic oscillations from
#    inflation using a new flexible estimator," MNRAS (2010): the binned bispectrum estimator.
# 6. O. H. E. Philcox, "Optimal estimation of the binned mask-free power spectrum, bispectrum, and
#    trispectrum on the full sky: scalar edition," arXiv:2303.08828 (2023): the binned trispectrum.
#
# Numbers follow the [reference list](../statistics.md#references) of The statistics.
