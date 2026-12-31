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
# # Parity-odd polyspectra: the hand of a map
#
# A cryo-EM reconstruction can come out as the mirror image of the true structure, and nothing in
# the data used to build it tells the two apart. Neither can the power spectrum, the FSC or the even
# polyspectra: they are unchanged by a mirror image. The **parity-odd** trispectrum changes sign.
# This notebook shows this on adenylate kinase, and uses it to tell whether a noisy map has the same
# hand as a reference.

# %%
import cryojax.simulator as cxs
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mmdf
import numpy as np

import cryospectra


jax.config.update("jax_enable_x64", True)
SIZE, SPACING = 96, 1.5

atoms = mmdf.read("pdb:4ake", assembly=False)
protein = atoms[(atoms["chain"] == "A") & (atoms["heteroatom_flag"] == "A")].copy()
protein[["x", "y", "z"]] = protein[["x", "y", "z"]].to_numpy() - protein[
    ["x", "y", "z"]
].to_numpy().mean(0)


def render(structure):
    """The structure's scattering potential on a grid."""
    potential = cxs.load_tabulated_volume(
        structure, include_b_factors=True, pdb_options={"center": False}
    )
    shape = cxs.AutoVolumeRenderFn(shape=(SIZE,) * 3, voxel_size=SPACING)
    return np.asarray(
        cxs.render_voxel_volume(potential, shape, output_type=cxs.RealVoxelGridVolume).values
    )


mirrored = protein.copy()
mirrored["x"] = -mirrored["x"]  # the mirror image, made from the atoms themselves
volume, mirror = render(protein), render(mirrored)
rotated = np.rot90(
    volume, axes=(0, 2)
)  # a rotated copy, turned in the viewing plane: the same hand

grid = cryospectra.FrequencyGrid((SIZE,) * 3, grid_spacing=SPACING)
shell_1, shell_2 = (np.asarray(s) for s in grid.valid_shell_pairs(first_shell=3))
keep = (shell_1 != shell_2) & (shell_2 <= 14)  # the parity-odd part needs two different shells
shell_1, shell_2 = shell_1[keep], shell_2[keep]
estimator = cryospectra.BinnedTrispectrum(grid, shell_1, shell_2, parity="both")
print(f"{len(shell_1)} pairs of shells, from {shell_1.min()} to {shell_2.max()}")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## The usual statistics cannot see the hand
#
# Three maps are compared throughout: the map; its **mirror image**, made by reflecting the atomic
# model ($x \to -x$); and a **rotated copy**, the same map turned by 90° about one axis. A rotation
# keeps the hand and a mirror image reverses it, so the rotated copy is the control: it should agree
# with the map wherever the mirror image disagrees.
#
# A map and its mirror image have the same power spectrum, and the same (even) trispectrum. Below,
# the trispectrum for one pair of shells, $(k_1, k_2) = (6, 10)$, against the scale of comparison
# $|\mathbf K|$: the average over every quadrilateral with legs on those shells meeting at a given
# $|\mathbf K|$, in physical units. The two curves coincide.

# %%
r_map, r_mirror, r_rotated = (jnp.fft.rfftn(x) for x in (volume, mirror, rotated))
k = np.asarray(grid.shell_centres())
own = {
    name: estimator(r)
    for name, r in [("map", r_map), ("mirror image", r_mirror), ("rotated copy", r_rotated)]
}
row = np.flatnonzero((shell_1 == 6) & (shell_2 == 10))[0]  # the pair of shells followed below
K = np.asarray(own["map"].wavevector_bins) - 0.5 / (SIZE * SPACING)  # |K| bin centres
even = {
    name: np.asarray(cryospectra.estimate_polyspectrum(sums))[row] for name, sums in own.items()
}
reached = np.isfinite(even["map"])

fig = plt.figure(figsize=(11, 7))
top = fig.add_gridspec(1, 3, left=0.05, right=0.95, top=0.95, bottom=0.55, wspace=0.05)
for n, (title, x) in enumerate(
    [("the map", volume), ("its mirror image", mirror), ("a rotated copy (90°)", rotated)]
):
    ax = fig.add_subplot(top[n])
    ax.imshow(x.sum(1)[24:72, 24:72], cmap="gray_r")  # viewed across the reflection, so it shows
    ax.set_title(title, fontsize=10)
    ax.axis("off")
bottom = fig.add_gridspec(1, 2, left=0.08, right=0.97, top=0.45, bottom=0.08, wspace=0.3)
axs = [None] + [fig.add_subplot(bottom[n]) for n in range(2)]  # axs[1], axs[2]: the spectra
for name, r, style in [("map", r_map, "-"), ("mirror image", r_mirror, "--")]:
    axs[1].semilogy(k, np.asarray(cryospectra.powerspectrum(r, grid)), style, label=name)
axs[1].set(xlabel="spatial frequency (1/Å)", ylabel="power spectrum", title="power spectrum")
axs[1].legend(frameon=False)
for name, style in [("map", "-"), ("mirror image", "--")]:
    axs[2].plot(K[reached], even[name][reached], style, label=name)
axs[2].set(
    xlabel="|K| (1/Å)", ylabel="trispectrum (connected)", title="trispectrum, shells 6 and 10"
)
axs[2].legend(frameon=False)

# %% [markdown]
# ## The parity-odd trispectrum sees it
#
# Weighting each quadrilateral by the triple product of its legs' directions,
# $\omega = \hat{\mathbf p}_1 \cdot (\hat{\mathbf p}_2 \times \hat{\mathbf p}_3)$, gives the
# **parity-odd** trispectrum: a mirror image reverses every triple product, and with it the sum.
# Divided by the map's own four-point power (the even sums of the same configurations), it is a
# dimensionless measure of the map's handedness at each pair of shells and $|\mathbf K|$:
#
# $$
# T^-(k_1, k_2; |\mathbf K|) = \frac{S^-_{aa}}{S_{aa}} ,
# $$
#
# $$
# S^-_{aa} = \sum \omega\, F_a(\mathbf p_1)\, F_a(\mathbf p_2)\, F_a^*(\mathbf p_3)\, F_a^*(\mathbf p_4) ,
# $$
#
# $$
# S_{aa} = \sum_{\mathbf K} |Q_{aa}(\mathbf K)|^2 ,
# $$
#
# for map $a$, where $S^-_{aa}$ runs over the quadrilaterals with legs on shells $k_1$ and $k_2$
# meeting at $\mathbf K$ in the bin, and $S_{aa}$ is the power of the map's pair map
# $Q_{aa}(\mathbf K) = \sum_{\mathbf p_1 + \mathbf p_2 = \mathbf K} F_a(\mathbf p_1) F_a(\mathbf p_2)$
# in the same bin (for two maps, the geometric mean of their pair maps' powers). The estimator
# computes the parity-odd sums with `parity="both"`, and
# `estimate_polyspectrum(sums, normalization="power", parity="odd")` reads $T^-$.
#
# Left, for shells 6 and 10: the mirror image gives exactly the negative of the map's values, and a
# rotated copy the same values. Right, every pair of shells and $|\mathbf K|$ bin at once: each
# point is one such value, the map's against the mirror image's (on the line $y = -x$) or the
# rotated copy's (on $y = x$).

# %% tags=["show-code"]
odd = {
    name: np.asarray(cryospectra.estimate_polyspectrum(sums, normalization="power", parity="odd"))
    for name, sums in own.items()
}

# %%
colours = {"map": "k", "mirror image": "tab:red", "rotated copy": "tab:blue"}
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for name, style in [("map", "-"), ("mirror image", "-"), ("rotated copy", ":")]:
    axs[0].plot(
        K[reached],
        odd[name][row][reached],
        style,
        color=colours[name],
        lw=2 if name == "rotated copy" else 1.5,
        label=name,
    )
axs[0].axhline(0, color="0.8", lw=0.8)
axs[0].set(xlabel="|K| (1/Å)", ylabel="parity-odd trispectrum, normalized", title="shells 6 and 10")
axs[0].legend(frameon=False)
everywhere = np.isfinite(odd["map"])
lim = np.nanmax(np.abs(odd["map"]))
for name in ("mirror image", "rotated copy"):
    axs[1].plot(
        odd["map"][everywhere], odd[name][everywhere], ".", ms=3, color=colours[name], label=name
    )
axs[1].plot([-lim, lim], [lim, -lim], ":", color="tab:red", lw=0.8)
axs[1].plot([-lim, lim], [-lim, lim], ":", color="tab:blue", lw=0.8)
axs[1].set(
    xlabel="the map's value",
    ylabel="the other map's value",
    title="every pair of shells and |K| bin",
)
axs[1].legend(frameon=False)
plt.tight_layout()
print("largest |map + mirror image|:", float(np.nanmax(np.abs(odd["map"] + odd["mirror image"]))))
print("largest |map - rotated copy|:", float(np.nanmax(np.abs(odd["map"] - odd["rotated copy"]))))

# %% [markdown]
# ## Comparing hands through noise
#
# To test a reconstruction's hand against a reference, compare their parity-odd trispectra: take
# each map's values at every pair of shells and $|\mathbf K|$ bin (the points of the right panel
# above), and correlate the two lists. This **hand agreement** is near $+1$ for the same hand and
# near $-1$ for opposite hands.
#
# Called on two half maps, the estimator builds one pair map from each, so independent noise adds
# nothing to the parity-odd sum on average, as for the FSC. Below, noisy half maps of the map and of
# its mirror image, against the clean map as reference, at increasing noise: the hands stay clearly
# apart up to noise about four times the map's standard deviation in each half map, and the signal
# fades beyond.

# %%
reference = odd["map"][everywhere]
rng = np.random.default_rng(0)
levels = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]


def hand_agreement(model, sigma):
    """The correlation, across configurations, of the parity-odd spectrum of two noisy half
    maps of `model` with the reference's."""
    halves = [jnp.fft.rfftn(model + sigma * rng.standard_normal(model.shape)) for _ in range(2)]
    candidate = np.asarray(
        cryospectra.estimate_polyspectrum(estimator(*halves), normalization="power", parity="odd")
    )
    both = np.isfinite(candidate[everywhere])  # very noisy configurations can be undefined
    return np.corrcoef(reference[both], candidate[everywhere][both])[0, 1]


results = {
    name: [[hand_agreement(model, level * volume.std()) for _ in range(2)] for level in levels]
    for name, model in [("same hand", volume), ("mirror image", mirror)]
}

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for (name, values), colour in zip(results.items(), ["tab:blue", "tab:red"]):
    values = np.asarray(values)
    ax.plot(levels, values, "o", color=colour, alpha=0.5)
    ax.plot(levels, values.mean(1), "-", color=colour, label=name)
ax.axhline(0, color="0.8", lw=0.8)
ax.set(
    xlabel="noise in each half map (× the map's standard deviation)",
    ylim=(-1.1, 1.1),
    xscale="symlog",
    ylabel="hand agreement\n(correlation of parity-odd trispectra)",
)
ax.set_xticks(levels, [f"{level:g}" for level in levels])  # the noise levels used
ax.legend(frameon=False)
plt.tight_layout()
