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
# # Organizing an ensemble of maps
#
# An ensemble of adenylate kinase maps mixes **composition** and **conformation**, the LID and NMP
# domains each turned about their hinges, in classes of unequal size, as in a real dataset: 16 maps
# of one copy (each domain at 0, 9, 19 or 28°), 9 of two copies (0, 14 or 28°), and only 4 of one
# copy with a bound nanobody (0 or 28°). Six junk maps are mixed in: two with random phases, two
# clusters of blobs (contamination), and two averages over random orientations (misalignment). Each
# map has its own level of noise, stronger at high resolution, as in real reconstructions. Can the
# maps be organized without labels?

# %%
import cryojax.simulator as cxs
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mmdf
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy.spatial.transform import Rotation
from sklearn.cluster import HDBSCAN

import cryospectra


SIZE, SPACING = 64, 2.0  # voxels, angstroms per voxel
XYZ = ["x", "y", "z"]
rng = np.random.default_rng(0)

atoms = mmdf.read("pdb:4ake", assembly=False)  # adenylate kinase: the crystal holds two copies
two_copies = atoms[atoms["heteroatom_flag"] == "A"]
one_copy = two_copies[two_copies["chain"] == "A"]
nb = mmdf.read("pdb:8zpm", assembly=False)  # the Nb6 nanobody
nanobody = nb[(nb["chain"] == "N") & (nb["heteroatom_flag"] == "A")].drop_duplicates(
    ["residue_id", "atom"]
)


def turn(structure, first, last, degrees):
    """Residues first..last of each copy turned rigidly about the axis through their two ends."""
    out = structure.copy()
    for chain in set(out["chain"]) - {"N"}:
        ca = out[(out["chain"] == chain) & (out["atom"] == "CA")].set_index("residue_id")[XYZ]
        a, b = ca.loc[first].to_numpy(), ca.loc[last].to_numpy()
        R = Rotation.from_rotvec(np.radians(degrees) * (b - a) / np.linalg.norm(b - a)).as_matrix()
        m = (out["chain"] == chain) & out["residue_id"].between(first, last)
        out.loc[m, XYZ] = (out.loc[m, XYZ].to_numpy() - a) @ R.T + a
    return out


def place_nanobody(target, other):
    """The nanobody against one copy, on the side away from the other copy, 3.5 Å from contact."""
    A, N = target[XYZ].to_numpy(), nanobody[XYZ].to_numpy() - nanobody[XYZ].to_numpy().mean(0)
    away = A.mean(0) - other[XYZ].to_numpy().mean(0)
    away /= np.linalg.norm(away)
    R = min(
        (Rotation.random(random_state=s).as_matrix() for s in range(200)),
        key=lambda R: np.ptp(N @ R.T @ away),
    )
    N = N @ R.T
    lo, hi = 0.0, 80.0
    for _ in range(40):  # slide out until the closest atoms are 3.5 Å apart
        mid = (lo + hi) / 2
        close = np.min(np.linalg.norm((N + A.mean(0) + mid * away)[:, None] - A[None], axis=-1))
        lo, hi = (mid, hi) if close < 3.5 else (lo, mid)
    placed = nanobody.copy()
    placed[XYZ] = N + A.mean(0) + hi * away
    return placed


with_nanobody = pd.concat(
    [one_copy, place_nanobody(one_copy, two_copies[two_copies["chain"] == "B"])]
)
everything = pd.concat([two_copies, with_nanobody])[XYZ].to_numpy()
frame = (everything.min(0) + everything.max(0)) / 2  # one frame for every map


def render(structure):
    placed = structure.copy()
    placed[XYZ] = placed[XYZ].to_numpy() - frame
    potential = cxs.load_tabulated_volume(
        placed, include_b_factors=True, pdb_options={"center": False}
    )
    shape = cxs.AutoVolumeRenderFn(shape=(SIZE,) * 3, voxel_size=SPACING)
    return np.asarray(
        cxs.render_voxel_volume(potential, shape, output_type=cxs.RealVoxelGridVolume).values
    )


maps, kinds, lid, nmp = [], [], [], []
design = [  # composition, structure, and the angles each domain is turned by: classes of unequal size
    ("one copy", one_copy, (0, 9, 19, 28)),
    ("two copies", two_copies, (0, 14, 28)),
    ("with nanobody", with_nanobody, (0, 28)),
]
for kind, base, angles in design:
    for a in angles:
        for b in angles:
            structure = turn(turn(base, 122, 159, a), 30, 59, b)  # the LID, then the NMP domain
            structure[XYZ] = structure[XYZ].to_numpy() + rng.normal(0, 0.2, (len(structure), 3))
            maps.append(render(structure)), kinds.append(kind), lid.append(a), nmp.append(b)
reference = maps[0]
F = np.fft.rfftn(reference)
for seed in (1, 2):  # junk: random phases, the same power spectrum
    phases = np.angle(np.fft.rfftn(np.random.default_rng(seed).standard_normal(reference.shape)))
    maps.append(np.fft.irfftn(np.abs(F) * np.exp(1j * phases), s=reference.shape, axes=(0, 1, 2)))
grid_points = np.stack(np.meshgrid(*[np.arange(SIZE)] * 3, indexing="ij"), -1)
for _ in range(2):  # junk: a cluster of blobs, as from contamination
    blobs = sum(
        np.exp(-np.sum((grid_points - c) ** 2, -1) / 2.0)
        for c in SIZE / 2 + rng.normal(0, 5, (60, 3))
    )
    maps.append(blobs * reference.sum() / blobs.sum())
centre = one_copy[XYZ].to_numpy().mean(0)
for seed in (3, 4):  # junk: one copy averaged over random orientations, as from misalignment
    turned = [
        one_copy.assign(**dict(zip(XYZ, ((one_copy[XYZ].to_numpy() - centre) @ R.T + centre).T)))
        for R in Rotation.random(12, random_state=seed).as_matrix()
    ]
    maps.append(np.mean([render(t) for t in turned], axis=0))
kinds += ["junk"] * 6
lid, nmp = np.array(lid + [np.nan] * 6), np.array(nmp + [np.nan] * 6)
clean = np.stack(maps)

# noise stronger at high resolution (a B-factor of 60 Å^2), at a different level in every map
k2 = sum(
    f**2
    for f in np.meshgrid(
        *[np.fft.fftfreq(SIZE, SPACING)] * 2, np.fft.rfftfreq(SIZE, SPACING), indexing="ij"
    )
)
shape_of_noise = np.exp(60 * k2 / 4)
noisy = []
for x, level in zip(clean, rng.uniform(0.5, 1.5, len(clean))):
    noise = np.fft.irfftn(
        np.fft.rfftn(rng.standard_normal(x.shape)) * shape_of_noise, s=x.shape, axes=(0, 1, 2)
    )
    noisy.append(x + level * x.std() * noise / noise.std())
kinds, n = np.array(kinds), len(clean)
print(f"{n} maps:", ", ".join(f"{(kinds == k).sum()} {k}" for k in dict.fromkeys(kinds)))
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %%
# rows: composition; columns: conformation (maps are ordered by kind, LID angle, NMP angle)
conformations = [("open", 0, 0), ("LID closed 28°", 28, 0), ("LID and NMP closed 28°", 28, 28)]
junk = [("junk: random phases", 0), ("junk: blobs", 2), ("junk: misaligned", 4)]
index_of = lambda kind, a, b: int(np.flatnonzero((kinds == kind) & (lid == a) & (nmp == b))[0])  # noqa: E731
junk_maps = np.flatnonzero(kinds == "junk")
crop = (slice(10, 54), slice(10, 54))  # the middle of each box, where the proteins are
fig, axs = plt.subplots(4, 3, figsize=(7, 9.2))
for row, kind in enumerate(["one copy", "two copies", "with nanobody"]):
    for col, (title, a, b) in enumerate(conformations):
        axs[row, col].imshow(clean[index_of(kind, a, b)].sum(0)[crop], cmap="gray_r")
        axs[row, col].set_title(title if row == 0 else "", fontsize=9)
    axs[row, 0].set_ylabel(kind, fontsize=10)
for col, (title, i) in enumerate(junk):
    axs[3, col].imshow(clean[junk_maps[i]].sum(0)[crop], cmap="gray_r")
    axs[3, col].set_title(title, fontsize=9)
axs[3, 0].set_ylabel("junk", fontsize=10)
for ax in axs.ravel():
    ax.set_xticks([]), ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
plt.tight_layout(h_pad=0.6, w_pad=0.3)

# %% [markdown]
# ## Comparing every pair
#
# The sums are computed once for every pair of maps; each comparison is then a **pooled
# correlation**, one number per pair of maps: the sums are added over every bin first, and the ratio
# taken last. For maps $a$ and $b$, and the FSC, over every shell $k$:
#
# $$
# \rho_{\mathrm{FSC}} = \frac{\sum_k C_{ab}(k)}{\sqrt{\sum_k C_{aa}(k)\, \sum_k C_{bb}(k)}} ,
# $$
#
# $$
# C_{xy}(k) = \operatorname{Re} \sum_{\mathbf p \in k} F_x(\mathbf p)\, F_y^*(\mathbf p) .
# $$
#
# For the TSC, the connected sums (each minus its disconnected part $D$), over every pair of shells
# $(k_1, k_2)$ and $|\mathbf K|$ bin:
#
# $$
# \rho_{\mathrm{TSC}} = \frac{\sum (S_{ab} - D_{ab})}{\sqrt{\sum (S_{aa} - D_{aa}) \,\sum (S_{bb} - D_{bb})}} ,
# $$
#
# $$
# S_{xy} = \operatorname{Re} \sum_{\mathbf K \in \text{bin}} Q_{xx}(\mathbf K)\, Q^*_{yy}(\mathbf K) ,
# $$
#
# with $x, y \in \{a, b\}$ and $Q_{xx}$ map $x$'s pair map. Ordered by the true
# design, the TSC shows each composition as a block. The FSC mostly shows the noise: a map's
# correlations follow its noise level, not its composition.

# %% tags=["show-code"]
grid = cryospectra.FrequencyGrid((SIZE,) * 3, grid_spacing=SPACING)
maps = jnp.fft.rfftn(jnp.asarray(np.stack(noisy), jnp.float32), axes=(1, 2, 3))
fsc_sums = cryospectra.BinnedFSC(grid)(maps)  # every pair of maps
tsc_sums = cryospectra.BinnedTSC(grid, minimum_frequency=1 / 50, maximum_frequency=1 / 11.5)(
    maps
)  # 50 to 11.5 Å


def gaussian(sigma):  # a weight on the scale of comparison |K|, favouring coarse scales
    return lambda k: np.exp(-(k**2) / (2 * sigma**2))


c_fsc = cryospectra.pairwise_correlation(fsc_sums)
c_uniform = cryospectra.pairwise_correlation(tsc_sums, connected=True)
c_coarse = cryospectra.pairwise_correlation(tsc_sums, gaussian(0.025), connected=True)
c_layout = cryospectra.pairwise_correlation(tsc_sums, gaussian(0.05), connected=True)

# %%
c_fsc, c_uniform, c_coarse, c_layout = (
    np.nan_to_num(np.asarray(c)) for c in (c_fsc, c_uniform, c_coarse, c_layout)
)  # pairs with nothing to pool count as unrelated
groups = list(dict.fromkeys(kinds))
true_order = np.lexsort((nmp, lid, [groups.index(k) for k in kinds]))
bounds = np.cumsum([(kinds == g).sum() for g in groups])[:-1] - 0.5
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, (title, c) in zip(axs, [("FSC", c_fsc), ("TSC, every scale", c_uniform)]):
    ax.imshow(c[np.ix_(true_order, true_order)], cmap="viridis", vmin=0, vmax=1)
    for b in bounds:
        ax.axhline(b, color="w", lw=1), ax.axvline(b, color="w", lw=1)
    ax.set_title(title)
    (
        ax.set_xticks([]),
        ax.set_yticks(
            np.r_[-0.5, bounds] + np.diff(np.r_[-0.5, bounds, n - 0.5]) / 2, groups, fontsize=8
        ),
    )
plt.tight_layout()


# %% [markdown]
# ## Organizing without labels
#
# Grouping needs a comparison in which moved material counts for little and added material for much:
# coarse scales, where a domain's motion hardly registers. A weight $w(|\mathbf K|)$ on each
# $|\mathbf K|$ bin focuses the pooled TSC on chosen scales of comparison,
#
# $$
# \rho^{w}_{\mathrm{TSC}} = \frac{\sum w(|\mathbf K|)\, (S_{ab} - D_{ab})}{\sqrt{\sum w(|\mathbf K|)\, (S_{aa} - D_{aa}) \,\sum w(|\mathbf K|)\, (S_{bb} - D_{bb})}} ,
# $$
#
# the table above being the uniform case, $w = 1$. Here, Gaussians
# $w = e^{-|\mathbf K|^2 / 2\sigma^2}$ favour coarse scales: $\sigma = 0.025$ Å$^{-1}$ (comparisons
# over about 40 Å and longer) for grouping, and $\sigma = 0.05$ Å$^{-1}$ for the layout.
# Density-based clustering (HDBSCAN) of the coarse correlations finds groups without being told how
# many, however small (here at least three maps), and sets isolated maps aside as junk. Within each
# group, a diffusion map of correlations at finer scales lays the maps out along their
# conformations. Given the maps in a random order:


# %%
def diffusion_map(correlations, n_components=2, n_neighbours=6):
    """Coordinates that follow chains of similar maps: a diffusion map of exp(-(1 - rho) / eps)."""
    unlike = 1 - correlations
    epsilon = np.median(np.sort(unlike, axis=1)[:, min(n_neighbours, len(unlike) - 1)])
    kernel = np.exp(-unlike / epsilon)
    kernel = kernel / np.outer(kernel.sum(1), kernel.sum(1))  # independent of how densely sampled
    values, vectors = np.linalg.eig(kernel / kernel.sum(1, keepdims=True))
    order = np.argsort(-values.real)
    return (vectors.real[:, order] * values.real[order])[:, 1 : n_components + 1]


shuffle = rng.permutation(n)
labels = HDBSCAN(min_cluster_size=3, metric="precomputed", copy=True).fit_predict(
    np.clip(1 - c_coarse[np.ix_(shuffle, shuffle)], 0, None)
)
found = sorted((shuffle[labels == g] for g in set(labels) - {-1}), key=len, reverse=True)
layouts = [diffusion_map(c_layout[np.ix_(g, g)]) for g in found]
order = np.concatenate(
    [g[np.argsort(x[:, 0])] for g, x in zip(found, layouts)] + [shuffle[labels == -1]]
)
set_aside = shuffle[labels == -1]
print(
    f"{len(found)} groups, each one composition:",
    ", ".join(f"{len(g)} {kinds[g[0]]}" for g in found)
    if all(len(set(kinds[g])) == 1 for g in found)
    else [list(kinds[g]) for g in found],
)
print(f"set aside: {len(set_aside)} maps, all junk: {bool(np.all(kinds[set_aside] == 'junk'))}")

colours = {
    "one copy": "tab:blue",
    "two copies": "tab:orange",
    "with nanobody": "tab:green",
    "junk": "tab:gray",
}
strip = ListedColormap([colours[g] for g in groups])
code_of = np.array([groups.index(k) for k in kinds])
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3))
for ax, (title, idx) in zip(
    axs, [("random order", shuffle), ("organized", order), ("true design", true_order)]
):
    ax.imshow(c_coarse[np.ix_(idx, idx)], cmap="viridis", vmin=0, vmax=1, extent=(0, n, n, 0))
    ax.imshow(
        code_of[idx][None],
        cmap=strip,
        vmin=-0.5,
        vmax=3.5,
        extent=(0, n, -1.5, -0.3),
        aspect="auto",
    )
    ax.set(xlim=(0, n), ylim=(n, -1.5), title=title, xticks=[], yticks=[])
fig.legend(
    handles=[plt.Line2D([], [], marker="s", ls="", color=c, label=g) for g, c in colours.items()],
    loc="lower center",
    ncol=4,
    frameon=False,
    title="true composition (strip)",
)
fig.subplots_adjust(bottom=0.18)

# %% [markdown]
# Within the one-copy group, the first two diffusion coordinates recover the two closing angles, which
# the method was never given:

# %%
k = next(i for i, g in enumerate(found) if kinds[g[0]] == "one copy")
group, coordinates = found[k], layouts[k]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (name, angle) in zip(axs, [("LID angle", lid), ("NMP angle", nmp)]):
    points = ax.scatter(*coordinates.T, c=angle[group], cmap="viridis", s=60)
    ax.set(
        xlabel="diffusion coordinate 1",
        ylabel="diffusion coordinate 2",
        title=f"coloured by the {name}",
    )
    plt.colorbar(points, ax=ax, label="degrees")
plt.tight_layout()
