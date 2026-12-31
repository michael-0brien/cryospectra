# %% [markdown]
# # Gradients and JAX transformations
#
# Every estimator and reader is a JAX function: it differentiates with `jax.grad`, compiles with
# `jax.jit`, and maps over inputs with `jax.vmap`. Here, two maps of adenylate kinase in different
# poses are aligned, rotation and shift together, by maximizing their pooled FSC with L-BFGS
# ([optax](https://optax.readthedocs.io)). The reference is a map made from the atomic model; the
# target, as from an experiment, is rendered in its own pose and carries noise that grows with
# resolution, reaching the signal's level near 8 Å.

# %%
import cryojax.ndimage as im
import cryojax.simulator as cxs
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mmdf
import numpy as np
import optax
from cryojax.rotations import SO3

import cryospectra


SIZE, SPACING = 48, 2.0
atoms = mmdf.read("pdb:4ake", assembly=False)
protein = atoms[(atoms["chain"] == "A") & (atoms["heteroatom_flag"] == "A")].copy()
xyz = protein[["x", "y", "z"]].to_numpy()
xyz = xyz - xyz.mean(0)
render_fn = cxs.AutoVolumeRenderFn(shape=(SIZE,) * 3, voxel_size=SPACING)


def render(coordinates):
    placed = protein.copy()
    placed[["x", "y", "z"]] = coordinates
    potential = cxs.load_tabulated_volume(
        placed, include_b_factors=True, pdb_options={"center": False}
    )
    return np.asarray(
        cxs.render_voxel_volume(potential, render_fn, output_type=cxs.RealVoxelGridVolume).values
    )


true_rotation = SO3.exp(jnp.radians(jnp.asarray([12.0, -20.0, 8.0]))).as_matrix()
true_shift = jnp.asarray([3.0, -2.0, 4.0])  # angstroms
reference = render(xyz)
clean = jnp.fft.rfftn(
    jnp.asarray(render(xyz @ np.asarray(true_rotation).T + np.asarray(true_shift)))
)
frequency = np.sqrt(
    sum(
        f**2
        for f in np.meshgrid(
            *[np.fft.fftfreq(SIZE, SPACING)] * 2, np.fft.rfftfreq(SIZE, SPACING), indexing="ij"
        )
    )
)
white = jnp.fft.rfftn(jnp.asarray(np.random.default_rng(0).standard_normal((SIZE,) * 3)))
at_8 = np.abs(frequency - 1 / 8) < 0.5 / (SIZE * SPACING)
growth = np.exp(20.0 * (frequency**2 - 1 / 64))  # noise amplitude grows with resolution
level = np.sqrt(
    np.mean(np.abs(clean[at_8]) ** 2) / np.mean(np.abs(white[at_8]) ** 2)
)  # equal at 8 A
target = clean + level * growth * white
grid = cryospectra.FrequencyGrid((SIZE,) * 3, grid_spacing=SPACING)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# The reference in a trial pose: its Fourier transform sampled at rotated frequencies, by cubic
# interpolation, then shifted by a phase.

# %% tags=["show-code"]
nz, ny, nx = jnp.meshgrid(  # integer frequencies, in cycles per box
    *[jnp.round(jnp.fft.fftfreq(SIZE) * SIZE).astype(int)] * 2,
    jnp.arange(SIZE // 2 + 1),
    indexing="ij",
)
k = jnp.stack([nx, ny, nz], -1) / SIZE  # each frequency's (x, y, z), cycles per voxel
# (-1)^(nx + ny + nz): the sampling's origin is the box centre; rfftn's is the corner
centred = 1 - 2 * ((nx + ny + nz) % 2)
sampled = im.prepare_sampling_fft(jnp.asarray(reference), interp="cubic")


def reference_at(rotation, shift):
    """The reference rotated by `rotation` (a 3 x 3 matrix) and shifted by `shift` angstroms."""
    q = k @ rotation  # R^T k: where each frequency comes from
    rotated = centred * im.map_frequencies(sampled, (q[..., 2], q[..., 1], q[..., 0]), order=3)
    return rotated * jnp.exp(-2j * jnp.pi * (k @ shift) / SPACING)


# %% [markdown]
# **`jax.grad`.** The loss is minus the pooled FSC (`pool_correlation`: the FSC's sums added over
# every shell before the ratio is taken, one number per pair of maps), and its gradient runs
# through the resampling and the FSC alike. A step moves the rotation by a tangent vector at the
# starting rotation, $R = R_0 \exp(\delta)$ (three numbers, small throughout, well-behaved wherever
# the pose is), and the shift by three more.
#
# **`jax.jit`.** One L-BFGS update (the loss, its gradient, and the optimizer's step) compiles into
# a single program.

# %% tags=["show-code"]
fsc = cryospectra.BinnedFSC(grid)
optimizer = optax.lbfgs()


def to_pose(params, start):  # params: a tangent vector at the start (3) and a shift (3)
    return start @ SO3.exp(params[:3]).as_matrix(), params[3:]


def loss(params, start):
    return -cryospectra.pool_correlation(fsc(reference_at(*to_pose(params, start)), target))


@jax.jit
def update(params, state, start):
    objective = lambda s: loss(s, start)  # noqa: E731
    value, gradient = optax.value_and_grad_from_state(objective)(params, state=state)
    updates, state = optimizer.update(
        gradient, state, params, value=value, grad=gradient, value_fn=objective
    )
    return optax.apply_updates(params, updates), state


# %% [markdown]
# **`jax.vmap`.** Alignment usually starts from several poses. Four starts, each 30° from the
# truth about a different axis, are aligned together: `vmap` runs the compiled update for all of
# them at once.

# %% tags=["show-code"]
axes = jnp.asarray([[1.0, -1.0, 2.0], [2.0, 1.0, -1.0], [-1.0, 2.0, 1.0], [1.0, 1.0, 1.0]])
starts = jnp.stack(
    [SO3.exp(jnp.radians(30.0) * a / jnp.linalg.norm(a)).as_matrix() @ true_rotation for a in axes]
)
offset = jnp.asarray([2.5, 2.0, -2.0])  # the shifts start off too

params = jnp.tile(jnp.concatenate([jnp.zeros(3), true_shift + offset]), (len(starts), 1))
states = jax.vmap(optimizer.init)(params)
batched_update = jax.vmap(update)
batched_loss = jax.jit(jax.vmap(loss))


def rotation_error(params):  # degrees, for each start
    rotations = jax.vmap(lambda s, r: to_pose(s, r)[0])(params, starts)
    return jnp.degrees(
        jnp.linalg.norm(
            jax.vmap(lambda r: SO3.from_matrix(r @ true_rotation.T).log())(rotations), axis=-1
        )
    )


history = [(-batched_loss(params, starts), rotation_error(params))]
for _ in range(25):
    params, states = batched_update(params, states, starts)
    history.append((-batched_loss(params, starts), rotation_error(params)))
similarity, error = (np.asarray(x) for x in zip(*history, strict=True))
for i, aligned in enumerate(params):
    print(
        f"start {i + 1}: rotation error {error[-1, i]:.2f}°, shift {np.round(np.asarray(aligned[3:]), 2)} Å"
    )
print(f"true shift {np.asarray(true_shift)} Å")

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
for i in range(len(starts)):
    left.plot(similarity[:, i], "o-", ms=3, label=f"start {i + 1}")
    right.semilogy(error[:, i], "o-", ms=3)
left.set(xlabel="L-BFGS step", ylabel="pooled FSC", title="similarity")
left.legend(frameon=False, fontsize=8)
right.set(xlabel="L-BFGS step", ylabel="rotation error (°)", title="rotation error")
plt.tight_layout()

# %% [markdown]
# The maps themselves, for the first start: central sections through the noisy target (gray;
# shown filtered to 8 Å, for display only) with the posed reference as a contour (red), in three
# planes, before and after.


# %%
def sections(rfft):
    volume = np.asarray(jnp.fft.irfftn(rfft, s=(SIZE,) * 3))
    middle = SIZE // 2
    return volume[middle], volume[:, middle], volume[:, :, middle]


shown = sections(target * np.exp(-0.5 * (frequency * 8.0 / 1.2) ** 2))  # a Gaussian filter near 8 Å
before = jnp.concatenate([jnp.zeros(3), true_shift + offset])
fig, axs = plt.subplots(2, 3, figsize=(9, 6.2))
for row, (title, chosen) in enumerate([("start", before), ("aligned", params[0])]):
    for col, (reference_section, target_section, plane) in enumerate(
        zip(
            sections(reference_at(*to_pose(chosen, starts[0]))),
            shown,
            ("xy", "xz", "yz"),
            strict=True,
        )
    ):
        ax = axs[row, col]
        ax.imshow(target_section, cmap="gray_r")
        ax.contour(
            reference_section,
            levels=[0.3 * reference_section.max()],
            colors="tab:red",
            linewidths=1.2,
        )
        ax.set_title(f"{title}, {plane} section", fontsize=9)
        ax.axis("off")
plt.tight_layout()
