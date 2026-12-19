# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "matplotlib",
#     "plotly",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go

    return go, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Least squares with QR: what $R$ is

    We want the $\hat{x}$ that makes $A\hat{x}$ as close as possible to $b$.
    With $A = QR$ the answer is

    $$R\,\hat{x} = Q^\top b.$$

    **The one idea of this notebook:** the columns of $Q$ and the columns of $A$ span the same plane,
    but describe it with different axes. $Q$'s axes are perpendicular and of unit length.
    $A$'s columns are skewed and of any length. **$R$ is the translation table between the two
    coordinate systems.**

    Move the sliders. Everything below updates.
    """)
    return


@app.cell
def _(mo):
    presets = {
        "Generic": [3.0, 0.0, 1.0, 1.0, 2.0, 0.5, 2.0, 1.5, 3.0],
        "Columns nearly parallel": [3.0, 0.0, 1.0, 3.0, 0.4, 1.1, 2.0, 1.5, 3.0],
        "Columns perpendicular": [2.0, 0.0, 0.0, 0.0, 1.5, 0.0, 2.0, 1.5, 3.0],
        "Fragile plane: a₂ tilted in y": [3.0, 0.0, 0.0, 3.0, 0.1, 0.0, 0.0, 3.0, 0.0],
        "Fragile plane: a₂ tilted in z": [3.0, 0.0, 0.0, 3.0, 0.0, 0.1, 0.0, 3.0, 0.0],
    }
    preset = mo.ui.dropdown(options=list(presets), value="Generic", label="Preset")
    preset
    return preset, presets


@app.cell
def _(mo, preset, presets):
    _v = presets[preset.value]
    _s = lambda val, lab: mo.ui.slider(-4, 4, step=0.1, value=val, label=lab, show_value=True)
    a1_ui = mo.ui.array([_s(_v[i], f"$(a_1)_{i + 1}$") for i in range(3)])
    a2_ui = mo.ui.array([_s(_v[3 + i], f"$(a_2)_{i + 1}$") for i in range(3)])
    b_ui = mo.ui.array([_s(_v[6 + i], f"$b_{i + 1}$") for i in range(3)])
    mo.hstack(
        [
            mo.vstack([mo.md("**Column $a_1$**"), *a1_ui]),
            mo.vstack([mo.md("**Column $a_2$**"), *a2_ui]),
            mo.vstack([mo.md("**Target $b$**"), *b_ui]),
        ],
        justify="space-around",
    )
    return a1_ui, a2_ui, b_ui


@app.cell
def _(a1_ui, a2_ui, mo, np):
    # Q and R depend on A only.
    a1 = np.array(a1_ui.value, dtype=float)
    a2 = np.array(a2_ui.value, dtype=float)
    A = np.column_stack([a1, a2])

    _r11 = np.linalg.norm(a1)
    _w = None
    if _r11 > 1e-9:
        q1 = a1 / _r11
        _r12 = q1 @ a2
        _w = a2 - _r12 * q1
        _r22 = np.linalg.norm(_w)
    mo.stop(
        _w is None or _r22 < 1e-6,
        mo.callout(
            mo.md(
                "**$A$ lost rank.** $a_2$ is a multiple of $a_1$ (or a column is zero): "
                "there is no plane, and $\\hat x$ is not unique. Move a slider."
            ),
            kind="danger",
        ),
    )
    q2 = _w / _r22
    Q = np.column_stack([q1, q2])
    R = np.array([[_r11, _r12], [0.0, _r22]])
    return A, Q, R, a1, a2, q1, q2


@app.cell
def _(Q, R, b_ui, np):
    # Everything that also depends on b.
    b = np.array(b_ui.value, dtype=float)
    c = Q.T @ b  # coordinates of the projection, in the q axes
    x_hat = np.linalg.solve(R, c)  # R is triangular: this is back substitution
    p = Q @ c  # the projection itself
    e = b - p  # residual
    return b, c, e, p, x_hat


@app.cell
def _(np):
    def num(v, sig=3):
        """A number for display: 3 significant figures, never rounded to a fake 0.00."""
        if abs(v) < 1e-12:
            return "0"
        return np.format_float_positional(v, precision=sig, unique=True, fractional=False, trim="-")

    def factor(v):
        """A number used as a factor: negative values get parentheses."""
        return f"({num(v)})" if v < 0 else num(v)

    def mat(M):
        rows = M if M.ndim == 2 else M[:, None]
        body = r" \\ ".join(" & ".join(num(v) for v in row) for row in rows)
        return r"\begin{bmatrix}" + body + r"\end{bmatrix}"

    return factor, mat, num


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Lay the plane flat: this is where $R$ lives

    Rotate the plane spanned by $a_1, a_2$ until it lies on the page, with $q_1$ pointing right and
    $q_2$ pointing up. Every vector in the plane now has two numbers, its $q$‑coordinates.

    * **Left:** the columns of $A$ in $q$‑coordinates. $a_1$ lands at $(r_{11}, r_{21}) = (r_{11}, 0)$
      and $a_2$ at $(r_{12}, r_{22})$. **Those are exactly the columns of $R$.**
    * **Right:** the projection $p$ of $b$, read in two coordinate systems.
      On the gray square grid (the $q$ axes) it sits at $Q^\top b$.
      On the skewed blue grid (the $a$ axes) it sits at $\hat x$: walk $\hat x_1$ copies of $a_1$,
      then $\hat x_2$ copies of $a_2$.
      $R$ converts the second address into the first: $R\hat x = Q^\top b$.
    """)
    return


@app.cell
def _(R, c, np, num, plt, x_hat):
    _a1f, _a2f = R[:, 0], R[:, 1]  # columns of A, flattened onto the plane
    _blue, _teal, _green, _gray = "#4c78a8", "#72b7b2", "#54a24b", "#999999"

    def _square_limits(pts):
        lo = np.minimum(pts.min(axis=0), -0.5) - 0.6
        hi = pts.max(axis=0) + 1.6
        mid, half = (lo + hi) / 2, (hi - lo).max() / 2
        return np.array([mid - half, mid + half]).T  # [[xlo, xhi], [ylo, yhi]]

    # Both panels stay local: origin, the columns and p. A long walk may leave the view.
    _limits = {
        "L": _square_limits(np.array([[0, 0], _a1f, _a2f])),
        "R": _square_limits(np.array([[0, 0], _a1f, _a2f, c])),
    }

    fig2d, (_axL, _axR) = plt.subplots(1, 2, figsize=(11, 5.2))

    def _vec(ax, v, color, label, start=(0, 0), lw=2.4, ls="-", off=(6, 6)):
        ax.annotate("", xy=(start[0] + v[0], start[1] + v[1]), xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=16))
        if label:
            ax.annotate(label, (start[0] + v[0], start[1] + v[1]), textcoords="offset points",
                        xytext=off, color=color, fontsize=13, fontweight="bold", annotation_clip=True)

    for _ax, _key in ((_axL, "L"), (_axR, "R")):
        _ax.set_xlim(*_limits[_key][0])
        _ax.set_ylim(*_limits[_key][1])
        _ax.set_aspect("equal")
        _ax.axhline(0, color="#222", lw=1)
        _ax.axvline(0, color="#222", lw=1)
        _ax.grid(True, color=_gray, lw=0.4, alpha=0.5)
        _ax.set_xlabel("$q_1$ coordinate")
        _ax.set_ylabel("$q_2$ coordinate")
        for _s in _ax.spines.values():
            _s.set_visible(False)
        _vec(_ax, (1, 0), "#222", "$q_1$", lw=1.6, off=(-14, 6))
        _vec(_ax, (0, 1), "#222", "$q_2$", lw=1.6, off=(-22, 2))

    # Left: columns of R
    _vec(_axL, _a1f, _blue, f"$a_1 = (r_{{11}}, r_{{21}}) = ({num(_a1f[0])},\\ 0)$", off=(8, -4))
    _vec(_axL, _a2f, _teal, f"$a_2 = ({num(_a2f[0])},\\ {num(_a2f[1])})$")
    _axL.plot([_a2f[0], _a2f[0]], [0, _a2f[1]], ls="--", color=_gray, lw=1.2)
    _axL.plot([0, _a2f[0]], [-0.3, -0.3], color=_teal, lw=3, solid_capstyle="butt")
    _axL.annotate(f"$r_{{12}}={num(_a2f[0])}$", (_a2f[0] / 2, -0.3), textcoords="offset points",
                  xytext=(0, -16), ha="center", color=_teal, fontsize=11)
    _axL.annotate(f"$r_{{22}}={num(_a2f[1])}$", (_a2f[0], _a2f[1] / 2), textcoords="offset points",
                  xytext=(6, 0), color=_teal, fontsize=11)
    _axL.set_title("Columns of $A$ in $q$-coordinates = columns of $R$", fontsize=12)

    # Right: the skewed a-grid, only over the visible window.
    # a-coordinates of the window corners tell which grid lines cross it.
    (_x0, _x1), (_y0, _y1) = _limits["R"]
    _corners = np.array([[_x0, _y0], [_x0, _y1], [_x1, _y0], [_x1, _y1]]).T
    _ab = np.linalg.solve(R, _corners)  # rows: a1-coordinate, a2-coordinate
    for _i, (_dir, _other) in enumerate(((_a1f, _a2f), (_a2f, _a1f))):
        _t_lo, _t_hi = _ab[_i].min(), _ab[_i].max()  # along this direction
        _k_lo, _k_hi = np.floor(_ab[1 - _i].min()), np.ceil(_ab[1 - _i].max())
        _step = max(1, int(np.ceil((_k_hi - _k_lo) / 30)))  # at most ~30 lines per family
        for _k in np.arange(_k_lo, _k_hi + 1, _step):
            _p0, _p1 = _k * _other + _t_lo * _dir, _k * _other + _t_hi * _dir
            _axR.plot([_p0[0], _p1[0]], [_p0[1], _p1[1]], color=_blue, lw=0.8, alpha=0.4)

    _vec(_axR, _a1f, _blue, "$a_1$", lw=1.8, off=(0, -18))
    _vec(_axR, _a2f, _teal, "$a_2$", lw=1.8, off=(-22, 2))
    _walk1 = x_hat[0] * _a1f
    # Plain lines, so the walk is clipped to the panel when x̂ is large.
    _axR.plot([0, _walk1[0]], [0, _walk1[1]], ls="--", color=_blue, lw=2.2)
    _axR.plot([_walk1[0], c[0]], [_walk1[1], c[1]], ls="--", color=_teal, lw=2.2)
    _inside = lambda pt: _x0 <= pt[0] <= _x1 and _y0 <= pt[1] <= _y1
    if _inside(_walk1):
        _axR.plot(*_walk1, "o", color=_blue, ms=5, zorder=5)
    if abs(x_hat[0]) > 0.15 and _inside(_walk1 / 2):
        _axR.annotate("$\\hat x_1 a_1$", _walk1 / 2, textcoords="offset points", xytext=(0, -18),
                      ha="center", color=_blue, fontsize=11)
    if abs(x_hat[1]) > 0.15 and _inside(_walk1 + x_hat[1] * _a2f / 2):
        _axR.annotate("$\\hat x_2 a_2$", _walk1 + x_hat[1] * _a2f / 2, textcoords="offset points",
                      xytext=(6, -4), color=_teal, fontsize=11)
    if not _inside(_walk1):
        _axR.text(0.02, 0.02, "The walk $\\hat x_1 a_1$ leaves the view:\n$\\hat x$ is large, $p$ is not.",
                  transform=_axR.transAxes, fontsize=10, color="#444", va="bottom",
                  bbox=dict(boxstyle="round", fc="white", ec=_gray))
    _axR.plot([c[0], c[0], 0], [0, c[1], c[1]], ls=":", color="#444", lw=1.2)
    _axR.plot(*c, "o", color=_green, ms=9, zorder=5)
    _axR.annotate(
        f"$p$\n$Q^\\top b = ({num(c[0])},\\ {num(c[1])})$\n$\\hat x = ({num(x_hat[0])},\\ {num(x_hat[1])})$",
        c, textcoords="offset points", xytext=(10, 8), color=_green, fontsize=12,
        bbox=dict(boxstyle="round", fc="white", ec=_green, alpha=0.9),
    )
    _axR.set_title("One point, two addresses: $R\\hat x = Q^\\top b$", fontsize=12)

    fig2d.tight_layout()
    fig2d
    return


@app.cell
def _(A, Q, R, c, mat, mo, x_hat):
    mo.md(
        rf"""
    ## 2. The same numbers as matrices

    $$
    \underbrace{{{mat(A)}}}_{{A}}
    =
    \underbrace{{{mat(Q)}}}_{{Q}}
    \underbrace{{{mat(R)}}}_{{R}}
    \qquad\qquad
    \underbrace{{{mat(R)}}}_{{R}}
    \underbrace{{{mat(x_hat)}}}_{{\hat x}}
    =
    \underbrace{{{mat(c)}}}_{{Q^\top b}}
    $$
    """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Where $R$ and $Q^\top b$ come from

    **Building $R$ (Gram–Schmidt).**

    $$
    q_1 = \frac{a_1}{\lVert a_1\rVert}, \qquad
    r_{12} = q_1^\top a_2, \qquad
    q_2 = \frac{a_2 - r_{12}\,q_1}{\lVert a_2 - r_{12}\,q_1\rVert}
    $$

    Every entry $r_{ij} = q_i^\top a_j$ answers one question:
    **how many steps along $q_i$ does it take to build $a_j$?**
    The entry below the diagonal is $r_{21} = q_2^\top a_1 = 0$, because $a_1$ is a multiple of $q_1$
    and $q_2 \perp q_1$. That is why $R$ is upper triangular.

    **Why the right-hand side is $Q^\top b$.** Split $b$ into the part in the plane and the residual:
    $b = p + e$, with $p = A\hat x = QR\hat x$ and $e$ perpendicular to the plane.
    Read both sides in $q$‑coordinates, that is, multiply by $Q^\top$:

    $$
    Q^\top b = Q^\top p + \underbrace{Q^\top e}_{0\ (e\,\perp\,q_1,\,q_2)}
    = \underbrace{Q^\top Q}_{I}\,R\hat x = R\hat x.
    $$

    So $Q^\top b$ is the $q$‑address of $p$, and $R\hat x$ is the same address computed from the $a$‑address $\hat x$.
    """)
    return


@app.cell
def _(R, c, factor, mo, num, x_hat):
    mo.md(
        rf"""
    ## 4. Solving $R\hat x = Q^\top b$ by back substitution

    Because $R$ is triangular, read it from the bottom row up:

    $$
    \begin{{aligned}}
    r_{{22}}\,\hat x_2 &= (Q^\top b)_2 &&\Rightarrow\quad
    \hat x_2 = \frac{{{num(c[1])}}}{{{num(R[1, 1])}}} \approx {num(x_hat[1])} \\
    r_{{11}}\,\hat x_1 + r_{{12}}\,\hat x_2 &= (Q^\top b)_1 &&\Rightarrow\quad
    \hat x_1 = \frac{{{num(c[0])} - {factor(R[0, 1])}\cdot{factor(x_hat[1])}}}{{{num(R[0, 0])}}} \approx {num(x_hat[0])}
    \end{{aligned}}
    $$

    In the picture: only $a_2$ has a $q_2$ component, so the height of $p$ fixes $\hat x_2$ alone.
    Then whatever is left along $q_1$ is paid for with $a_1$.
    """
    )
    return


@app.cell
def _(R, mo, np, num, x_hat):
    _cond = np.linalg.cond(R)
    mo.md(
        rf"""
    ## 5. Experiments

    | | value |
    |---|---|
    | $r_{{22}}$ (the part of $a_2$ that is new) | **{num(R[1, 1])}** |
    | condition number of $R$ | **{num(_cond)}** |
    | $\lVert \hat x\rVert$ | **{num(np.linalg.norm(x_hat))}** |

    1. **Preset "Columns nearly parallel", then nudge $b$.** $r_{{22}}$ is small and the blue grid is
       squashed into thin slivers. A small change in $b$ moves $p$ by at most that much, but it moves
       $\hat x$ a lot. With $A$ fixed, a bad $R$ makes $\hat x$ fragile, not the projection.
    2. **Switch between the two "Fragile plane" presets.** They differ by $0.1$ in one entry of $a_2$.
       In the first the plane contains $b$, so $p = b$. In the second the plane is perpendicular to $b$,
       so $p = 0$. When the columns are nearly parallel, a small change in $A$ can turn the whole plane:
       then $p$ is fragile too.
    3. **Preset "Columns perpendicular".** $r_{{12}} = 0$: $R$ is diagonal and the blue grid is a stretched
       copy of the gray one. Each $\hat x_i$ is one division.
    4. **Move only $b$.** $R$ does not change, because it depends on $A$ alone. Only $Q^\top b$ and $\hat x$ move.
    5. **Push $b$ into the plane** (make the residual zero). Then $p = b$ and $A\hat x = b$ exactly.

    $p = QQ^\top b$ contains no $R$ at all. $R$ is only needed to go back from the $q$ axes to the $a$ axes.
    """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Optional: the picture in 3D

    $b$ sticks out of the plane spanned by $a_1, a_2$. Least squares drops it straight down
    to $p = A\hat x$. The red residual $e = b - p$ is perpendicular to the plane.
    Drag to rotate.
    """)
    return


@app.cell
def _(a1, a2, b, e, go, np, p, q1, q2):
    def arrow(v, color, name, start=None, dash=None, width=6):
        s = np.zeros(3) if start is None else start
        return go.Scatter3d(
            x=[s[0], s[0] + v[0]], y=[s[1], s[1] + v[1]], z=[s[2], s[2] + v[2]],
            mode="lines+markers+text", text=["", name], textposition="top center",
            marker=dict(size=[0, 4], color=color), line=dict(color=color, width=width, dash=dash),
            name=name, hoverinfo="name",
        )

    _ext = 1.2 * max(np.linalg.norm(a1), np.linalg.norm(a2), np.linalg.norm(b), 1.0)
    _u, _v = np.meshgrid(np.linspace(-_ext, _ext, 2), np.linspace(-_ext, _ext, 2))
    _plane = _u[..., None] * q1 + _v[..., None] * q2

    fig3d = go.Figure(
        [
            go.Surface(
                x=_plane[..., 0], y=_plane[..., 1], z=_plane[..., 2], opacity=0.18,
                showscale=False, colorscale=[[0, "#4c78a8"], [1, "#4c78a8"]], hoverinfo="skip", name="col(A)",
            ),
            arrow(a1, "#4c78a8", "a₁"),
            arrow(a2, "#72b7b2", "a₂"),
            arrow(q1, "#333333", "q₁", width=4),
            arrow(q2, "#333333", "q₂", width=4),
            arrow(b, "#f58518", "b"),
            arrow(p, "#54a24b", "p = Ax̂"),
            arrow(e, "#e45756", "e", start=p, dash="dash", width=4),
        ]
    )
    fig3d.update_layout(
        height=460, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        scene=dict(aspectmode="data", xaxis_title="", yaxis_title="", zaxis_title="",
                   camera=dict(eye=dict(x=1.4, y=1.2, z=0.9))),
    )
    fig3d
    return


if __name__ == "__main__":
    app.run()
