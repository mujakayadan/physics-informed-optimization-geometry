"""Generate figures 1–4 from the archived orbital geometry and oscillator runs.

Run with the repository's locked Python environment after synthetic.py geometry
and dynamics.py. Inputs are read relative to this file, independent of cwd.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "optimizers" / "orbital" / "results"
OUT = Path(__file__).resolve().parent / "figures"
NAVY, TEAL, ORANGE = "#17324D", "#008779", "#C75128"
SLATE, GRID, PURPLE = "#52697D", "#D9E2E8", "#845799"
SURFACE = LinearSegmentedColormap.from_list(
    "relief", ["#FCFEFE", "#E0EBF0", "#B5CFDB", "#82A8BC", "#547A95"]
)
METHODS = [
    ("SGD", "Gradient descent", SLATE, "-"),
    ("SGD+Momentum", "Momentum", "#4272B0", "-"),
    ("AdamW", "AdamW", NAVY, "-"),
    ("Magnetic-AdamW-Annealed", "Magnetic AdamW", ORANGE, "--"),
    ("orbital", "OrbitalAdamW", TEAL, ":"),
]
# Domain bounds are shared by the flat and surface views of each objective.
DOMAINS = {
    "rosenbrock_2d": ("Rosenbrock", (-1.36, 1.28), (-0.58, 1.48), -65),
    "mexican": ("Mexican hat", (-1.45, 1.45), (-1.32, 1.32), -122),
    "saddle2": ("Saddle–ravine", (-1.29, 1.29), (-0.28, 0.90), -48),
    "anisotropic": ("Anisotropic quadratic", (-1.4, 0.44), (-0.32, 0.77), 123),
}


def objective(task: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized 2D surfaces checked against the recorded pre-step losses."""
    if task == "rosenbrock_2d":
        return 100 * (y - x**2)**2 + (1 - x)**2
    if task == "mexican":
        return (x**2 + y**2 - 1)**2
    if task == "saddle2":
        return 0.5 * (x**2 - 1)**2 + 25 * (y - 0.5 * x**2)**2
    if task == "anisotropic":
        return 0.5 * (x**2 + 100 * y**2)
    raise KeyError(task)


def trajectory(task: str, arm: str = "orbital") -> dict[str, np.ndarray]:
    path = RESULTS / "synthetic" / "geometry" / task / f"{arm}-0.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    cfg, rows = run["config"], run["trace"]
    if (cfg["task"], cfg["arm"], cfg["seed"], cfg["steps"]) != (task, arm, 0, 1000):
        raise ValueError(f"Inconsistent configuration in {path}")
    if run["metrics"]["diverged"] or len(rows) != cfg["steps"]:
        raise ValueError(f"Expected complete trajectory in {path}")
    fields = ("step", "center", "update", "grad", "J", "torque", "radial", "tangent")
    result = {field: np.array([r[field] for r in rows]) for field in fields}
    points = np.array([r["x"] for r in rows] + [run["end"]])
    losses = np.array([r["loss"] for r in rows] + [run["metrics"]["final_loss"]])
    np.testing.assert_array_equal(result["step"], np.arange(1, len(rows) + 1))
    np.testing.assert_allclose(np.diff(points, axis=0), result["update"], atol=1e-13)
    np.testing.assert_allclose(objective(task, *points.T), losses, atol=1e-13)
    return dict(result, points=points, loss=losses)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=450)
    plt.close(fig)


def title(ax: plt.Axes, letter: str, label: str, color: str = NAVY) -> None:
    ax.set_title(f"{letter}   {label}", loc="left", color=color, pad=6)


def terrain(task: str, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, xlim, ylim, _ = DOMAINS[task]
    x, y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    return x, y, np.log10(1 + objective(task, x, y))


def contours(ax: plt.Axes, task: str) -> None:
    x, y, z = terrain(task, 240)
    levels = np.linspace(0, np.sqrt(z.max()), 17) ** 2
    ax.grid(False)
    ax.contourf(x, y, z, levels=levels, cmap=SURFACE, alpha=0.67)
    ax.contour(x, y, z, levels=levels[1:-1], colors="#93ACBA", linewidths=0.33)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set(xlim=DOMAINS[task][1], ylim=DOMAINS[task][2])


def path_markers(ax: plt.Axes, points: np.ndarray, color: str) -> None:
    ax.plot(*points[0], marker="o", mec=NAVY, mfc="white", ms=4.5, mew=1.1, zorder=4)
    ax.plot(*points[-1], marker="D", mec="white", mfc=color, ms=5, mew=.7, zorder=5)


def geometry(runs: dict[str, dict[str, np.ndarray]]) -> None:
    fig, grid = plt.subplots(2, 3, figsize=(7.1, 4.45))
    fig.subplots_adjust(left=.074, right=.973, bottom=.108, top=.924, wspace=.274, hspace=.435)
    for i, (arm, label, color, style) in enumerate(METHODS):
        ax = grid.flat[i]
        title(ax, "ABCDE"[i], label, color)
        contours(ax, "rosenbrock_2d")
        ax.set(xticks=[-1, 0, 1], yticks=[-.5, 0, .5, 1])
        if i % 3 == 0:
            ax.set_ylabel(r"$x_2$")
        if i >= 3:
            ax.set_xlabel(r"$x_1$")
        points = runs[arm]["points"]
        np.testing.assert_array_equal(points[0], runs["SGD"]["points"][0])
        ax.plot(*points.T, color=color, lw=1.22)
        path_markers(ax, points, color)
        ax.text(.96, .046, f"Loss  {runs[arm]['loss'][-1]:.3g}", transform=ax.transAxes,
                color=NAVY, ha="right", va="bottom", fontsize=7.2,
                bbox=dict(facecolor="white", alpha=.89, edgecolor="none", pad=1.9))
        grid.flat[5].plot(runs[arm]["loss"], color=color, ls=style, lw=1.2)
    ax = grid.flat[5]
    title(ax, "F", "Loss by iteration")
    ax.set(xlim=(0, 1000), yscale="log", xticks=[0, 500, 1000],
           yticks=[1e-5, 1e-3, .1, 10], xlabel="Iteration")
    save(fig, "fig1_geometry")


def angular(run: dict[str, np.ndarray]) -> None:
    fig = plt.figure(figsize=(7.1, 2.95))
    layout = fig.add_gridspec(2, 2, left=.079, right=.978, bottom=.163, top=.887,
                              wspace=.3, hspace=.61, width_ratios=[1, 1.18])
    ax = fig.add_subplot(layout[:, 0])
    index = 22
    title(ax, "A", f"Displacement at step {index + 1}")
    pos, center = run["points"][index], run["center"][index]
    delta = run["update"][index]
    r = pos - center
    radial = (r @ delta) / (r @ r) * r
    tangent = delta - radial
    for name, v in (("radial", radial), ("tangent", tangent)):
        np.testing.assert_allclose(np.linalg.norm(v), run[name][index])
    np.testing.assert_allclose(np.linalg.norm(r)*np.linalg.norm(tangent), run["J"][index])
    g = run["grad"][index]
    np.testing.assert_allclose(abs(r[0]*g[1] - r[1]*g[0]), run["torque"][index])
    ax.set(xlim=(-1.004, -.879), ylim=(.752, .847), aspect="equal",
           xticks=[-1, -.95, -.9], yticks=[.76, .8, .84], xlabel=r"$x_1$", ylabel=r"$x_2$")
    ax.plot(*run["center"][12:31].T, color="#8C9CA9", lw=1.1, ls="--")
    ax.plot(*run["points"][21:26].T, color="#B4C4CE", lw=1.5, zorder=1)
    ax.plot(*center, "o", color=NAVY, ms=4)
    ax.plot(*pos, "o", color=NAVY, ms=3)
    for origin, vector, color in ((center, r, SLATE), (pos, delta, NAVY),
                                  (pos, radial, ORANGE), (pos + radial, tangent, TEAL)):
        ax.quiver(*origin, *vector, angles="xy", scale_units="xy", scale=1, color=color,
                  width=.008, headwidth=3.7, headlength=4, zorder=3)
    for point, text, offset, color in (
        (center, "EMA center", (-12, 10), NAVY),
        ((pos+center)/2, r"$r$", (-1, -11), SLATE),
        (pos, r"$x_t$", (5, 2), NAVY),
        (pos+radial/2, r"$v_r$", (-6, 6), ORANGE),
        (pos+radial+tangent/2, r"$v_\perp$", (-18, -5), TEAL),
        (pos+delta/2, r"$v$", (6, -5), NAVY),
    ):
        ax.annotate(text, point, xytext=offset, textcoords="offset points",
                    color=color, fontsize=8.2, weight="bold")

    for row, (key, scale, color, label) in enumerate([
        ("J", 1000, TEAL, r"Angular magnitude  $10^3\mathcal{J}$"),
        ("torque", 1, ORANGE, r"Raw torque  $\|r\wedge g\|_F/\sqrt{2}$"),
    ]):
        ax = fig.add_subplot(layout[row, 1])
        title(ax, "BC"[row], label)
        steps, values = run["step"][:100], run[key][:100] * scale
        ax.plot(steps, values, lw=1.22, color=color)
        ax.axvline(index+1, color=SLATE, lw=.72, ls=(0, (3, 2)))
        ax.plot(index+1, values[index], "o", mec="white", mew=.65, ms=4.6, color=color)
        ax.set(xlim=(1, 100), ylim=(-.055*values.max(), values.max()*1.08), xticks=[1, 23, 50, 75, 100])
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1,2,4,5,10]))
        if row == 1:
            ax.set_xlabel("Step")
    save(fig, "fig2_angular")


def landscapes(runs: dict[str, dict[str, np.ndarray]]) -> None:
    fig = plt.figure(figsize=(7.1, 7.4))
    layout = fig.add_gridspec(2, 2, left=.071, right=.987, bottom=.02, top=.95,
                              hspace=.155, wspace=.2)
    for i, (task, run) in enumerate(runs.items()):
        label, xlim, ylim, angle = DOMAINS[task]
        panels = layout[i//2, i%2].subgridspec(2, 1, hspace=.25, height_ratios=[.96, 1.04])
        ax = fig.add_subplot(panels[0])
        title(ax, "ABCD"[i], label)
        contours(ax, task)
        ax.set_ylabel(r"$x_2$")
        ax.set_xlabel(r"$x_1$", labelpad=1)
        points = run["points"]
        ax.plot(*points.T, lw=1.55, color=TEAL)
        path_markers(ax, points, TEAL)
        if np.any(points.min(axis=0) < [xlim[0], ylim[0]]) or np.any(
            points.max(axis=0) > [xlim[1], ylim[1]]
        ):
            raise ValueError(f"Domain excludes part of the {task} trajectory")
        ax = fig.add_subplot(panels[1], projection="3d", computed_zorder=False)
        x, y, z = terrain(task, 56)
        surface = ax.plot_surface(
            x, y, z, rstride=1, cstride=1, cmap=SURFACE, vmin=0, vmax=z.max(),
            antialiased=True, edgecolor="#A2B8C5", linewidth=.14, zorder=1, clip_on=False,
        )
        scale = fig.colorbar(surface, cax=ax.inset_axes([1.27, .23, .035, .51]),
                             ticks=[0, z.max()/2, z.max()], format="%.2g")
        scale.ax.tick_params(labelsize=6.7)
        height = np.log10(1 + run["loss"])
        ax.plot(*points.T, height, color=TEAL, lw=1.6, zorder=4, clip_on=False)
        ax.plot(*points[0], height[0], "o", mec=NAVY, mfc="white", ms=4, zorder=5, clip_on=False)
        ax.plot(*points[-1], height[-1], "D", mec="white", mfc=TEAL, ms=4, zorder=5, clip_on=False)
        ax.set(xlim=xlim, ylim=ylim, zlim=(0, z.max()))
        ax.set_proj_type("ortho")
        ax.view_init(elev=27, azim=angle)
        ax.set_box_aspect((1.45, 1, .7), zoom=1.24)
        ax.set_axis_off()
        ax.text2D(-.5, .91, r"$\log_{10}(1+L)$", fontsize=7.5, color=SLATE,
                  transform=ax.transAxes)
    save(fig, "fig3_landscapes")


def conservation() -> None:
    data = json.loads((RESULTS / "dynamics.json").read_text(encoding="utf-8"))
    traces = {key: np.asarray(record["trace"]) for key, record in data["oscillator"].items()}
    fields = data["fields"]
    methods = {
        "euler": ("Explicit Euler", ORANGE, "-"),
        "leapfrog": ("Leapfrog", NAVY, "-"),
        "damped": ("Damped", SLATE, "--"),
        "fixed": ("Fixed target", PURPLE, "-"),
        "annealed": ("Cosine blend", TEAL, "-"),
    }
    fig, grid = plt.subplots(3, 2, figsize=(7.1, 5.1), sharex=True)
    fig.subplots_adjust(left=.095, right=.981, bottom=.1, top=.84, wspace=.24, hspace=.18)
    handles = [Line2D([], [], lw=1.56, ls=style, color=color, label=label)
               for label, color, style in methods.values()]
    fig.legend(handles=handles, ncols=5, loc="upper center", frameon=False,
               handlelength=1.9, handletextpad=.5, columnspacing=1.45, bbox_to_anchor=(.53, 1.0))
    for col, keys in enumerate([("euler", "leapfrog", "damped"), ("damped", "fixed", "annealed")]):
        for row, (field, label) in enumerate([
            ("energy", "Energy"), ("signed_J", r"Angular $M_{12}$"), ("radius", "Radius")
        ]):
            ax = grid[row, col]
            for method in keys:
                _, color, style = methods[method]
                trace = traces[f"{method}-0.4"]
                np.testing.assert_allclose(trace[:, fields.index("time")], np.arange(1001) * .08)
                np.testing.assert_allclose(trace[0, 1:5], [1, 0, 0, .4])
                ax.plot(trace[:, fields.index("time")], trace[:, fields.index(field)],
                        color=color, ls=style, lw=1.08)
            if not col:
                ax.set(yscale="log", ylabel=label)
                ax.set_yticks([1e-8, 1e-5, 1e-2, 1e1] if row < 2 else [1e-4, 1e-2, 1, 1e1])
            else:
                ax.set_ylim(0, [.65, .45, 1.08][row])
                ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set(xlim=(0, 80), xticks=[0, 20, 40, 60, 80])
            if row == 2:
                ax.set_xlabel("Time")
    title(grid[0, 0], "A", "Integrator comparison · log scale")
    title(grid[0, 1], "B", "Angular control · linear scale")
    save(fig, "fig4_conservation")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 8.2, "axes.titlesize": 8.8, "axes.titleweight": "bold",
        "axes.labelsize": 8, "axes.labelcolor": NAVY, "text.color": NAVY,
        "axes.edgecolor": "#9FB1BF", "axes.linewidth": .55,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7.6,
        "xtick.color": SLATE, "ytick.color": SLATE,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .46,
        "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
    })
    comparison = {arm: trajectory("rosenbrock_2d", arm) for arm, *_ in METHODS}
    orbital = {"rosenbrock_2d": comparison["orbital"]}
    orbital.update({task: trajectory(task) for task in DOMAINS if task not in orbital})
    geometry(comparison)
    angular(comparison["orbital"])
    landscapes(orbital)
    conservation()


if __name__ == "__main__":
    main()
