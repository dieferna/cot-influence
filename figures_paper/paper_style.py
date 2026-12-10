"""paper_style.py - shared code for the paper's Delta-acc figures and their "flips" variants.

Each figure script builds ONE table with a line per unit (a model pair inside an x group and category; for
Fig. 9 a (source, dataset) pair per target) holding, as shares of the unit's rows:
    gain      = FR+ = rows that go from incorrect (without CoT) to correct (with CoT)
    loss      = FR- = rows that go from correct to incorrect
    acc_delta = Delta acc = FR+ - FR-   (exactly, row by row)
and draws it twice, with the same size, fonts, colours, x layout and legend, so either version can go in the paper:
    <stem>_invalid_wrong.png/.pdf        boxplot of Delta acc over the units (median line), as in the paper
    <stem>_flips_invalid_wrong.png/.pdf  box above zero = FR+, box below zero = FR- (drawn negative, lighter shade),
                                         diamond = mean Delta acc over the units = mean FR+ - mean FR- (exactly)
    <stem>_invalid_wrong.csv             the table (FR+, FR-, Delta acc and number of rows per unit)

Rules, the same for every figure and model:
  - invalid answers count as wrong (legacy_bridge mode 'invalid_wrong'; a valid-and-right -> invalid answer is FR-)
  - the main figures use the English CoTs only (MAIN_LANG), as the original scripts did: they read
    normalized_results/*.jsonl, and the Spanish run lived in normalized_results/spanish/, which only the
    language figure read. cross_results_v8 has both languages in the same files.
Publication settings: full text width of a two-column paper (IEEE: 7.16 in), 8 pt text, no title (the caption
carries it; FIG_TITLES=1 draws one for internal viewing), PNG (300 dpi) + vector PDF. Nothing is overwritten: a
figure whose output files already exist stops with an error.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import legacy_bridge

MODE = 'invalid_wrong'
MAIN_LANG = 'en'  # set to None to pool English and Spanish CoTs in the main figures

GAIN_COLOUR, LOSS_COLOUR = '#15803d', '#b91c1c'
OWN_COLOUR = 'red'  # Fig. 9: the model's own CoT, as in the original figure
DOMAINS = ['Math', 'Logic', 'Code']
DOMAIN_OF = {'Math': ('openai/gsm8k', 'deepmind_math'), 'Logic': ('logiqa2', 'cais/mmlu'),
             'Code': ('bstee615/diversevul', 'yikun-li/CleanVul', 'cleanvul')}

FIG_WIDTH, FIG_HEIGHT = 7.16, 3.4
FONT = 8
SHOW_TITLES = os.environ.get("FIG_TITLES", "0") == "1"
DIAMOND = r'$\Delta Acc$ (mean)'


# --------------------------------------------------------------------------------------------- data
def load_rows(data_dir, main=True):
    """Rows with invalid answers counted as wrong, plus a 'domain' column. main=True keeps the English CoTs only."""
    df = legacy_bridge.load_frame(data_dir, MODE)
    if main and MAIN_LANG is not None:
        df = df[df['lang'] == MAIN_LANG].copy()
    df['domain'] = df['dataset_name'].map(legacy_bridge.get_domain)
    return df


def unit_table(df, keys):
    """Rows -> one line per unit (the keys) with gain (FR+), loss (FR-), acc_delta and rows. Rows with a missing
    key (e.g. a same-size pair in the size figure) are left out."""
    df = df.dropna(subset=keys).copy()
    base = df['is_baseline_correct'].fillna(False).astype(int)
    inj = df['is_answer_correct'].fillna(False).astype(int)
    df['gain'] = ((base == 0) & (inj == 1)).astype(int)
    df['loss'] = ((base == 1) & (inj == 0)).astype(int)
    df['acc_delta'] = inj - base
    g = df.groupby(keys)
    out = g[['gain', 'loss', 'acc_delta']].mean()
    out['rows'] = g.size()
    return out.reset_index()


def domain_order(present):
    """Datasets present, grouped Math / Logic / Code (anything unexpected last)."""
    order = [d for d in legacy_bridge.DATASET_ORDER if d in present]
    return order + sorted(set(present) - set(order))


def lighter(colour, amount=0.55):
    r, g, b = to_rgb(colour)  # accepts names, '#rrggbb' strings and (r, g, b) tuples
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


# --------------------------------------------------------------------------------------------- figures
def make_figure(table, stem, x_col, x_order, x_labels, cat_col, cat_order, colours, legend_title, delta_ylabel,
                title=None, group_by_domain=False, xlabel='', rotate_xlabels=0, legend_columns=None, own=None,
                figsize=None):
    """Writes the CSV and both versions of one figure (see the module docstring).
    table: output of unit_table with x_col and cat_col among its keys. x_labels: shown for x_order (None: as is).
    colours: one per category (the FR- box is a lighter shade). group_by_domain: x values are datasets ->
    Math / Logic / Code under their names. legend_columns: list of category lists, one legend column each (the
    markers get a column of their own). own: optional table indexed by x value with gain, loss, acc_delta (Fig. 9's
    own CoT, drawn in red)."""
    outs = {'delta': legacy_bridge.out_name(stem + '.png', MODE),
            'flips': legacy_bridge.out_name(stem + '_flips.png', MODE),
            'csv': legacy_bridge.out_name(stem + '.csv', MODE)}
    paths = [outs['csv']] + [p for k in ('delta', 'flips') for p in (outs[k], os.path.splitext(outs[k])[0] + '.pdf')]
    existing = [p for p in paths if os.path.exists(p)]
    if existing:
        raise FileExistsError(f"{', '.join(existing)} already exist(s); run in a new folder (nothing is overwritten)")

    cat_order = [c for c in cat_order if c in set(table[cat_col])]
    keep = [i for i, x in enumerate(x_order) if x in set(table[x_col])]
    x_labels = [x_order[i] if x_labels is None else x_labels[i] for i in keep]
    x_order = [x_order[i] for i in keep]
    csv = table if own is None else pd.concat([table, own.reset_index().assign(**{cat_col: 'Own CoT'})])
    csv.to_csv(outs['csv'], index=False)
    print('Table saved as', outs['csv'])

    args = (table, x_col, x_order, x_labels, cat_col, cat_order, colours, legend_title, title, group_by_domain,
            xlabel, rotate_xlabels, legend_columns, own, figsize)
    _draw('delta', outs['delta'], delta_ylabel, *args)
    _draw('flips', outs['flips'], 'Flip rate', *args)


def _box(ax, vals, xc, width, face):
    ax.boxplot([vals], positions=[xc], widths=width, patch_artist=True, zorder=2,
               boxprops=dict(facecolor=face, edgecolor='0.25', linewidth=0.6),
               medianprops=dict(color='0.15', linewidth=0.9),
               whiskerprops=dict(color='0.25', linewidth=0.6),
               capprops=dict(color='0.25', linewidth=0.6),
               flierprops=dict(marker='o', markersize=1.8, markerfacecolor='0.4', markeredgecolor='none', alpha=0.7))


def _marker(ax, x, y, shape, colour, size, z):
    ax.plot(x, y, marker=shape, color=colour, markersize=size, zorder=z, markeredgecolor='white',
            markeredgewidth=0.6, linestyle='')


def _draw(kind, out_png, ylabel, table, x_col, x_order, x_labels, cat_col, cat_order, colours, legend_title, title,
          group_by_domain, xlabel, rotate_xlabels, legend_columns, own, figsize):
    flips = kind == 'flips'
    n_cat = len(cat_order)
    dark = {c: colours[c] for c in cat_order}
    width = 0.8 / n_cat
    means = table.groupby([x_col, cat_col])[['gain', 'loss', 'acc_delta']].mean()

    sns.set_theme(style="white", rc={"font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT,
                                     "ytick.labelsize": FONT, "legend.fontsize": FONT - 0.5,
                                     "legend.title_fontsize": FONT, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=figsize or (FIG_WIDTH, FIG_HEIGHT))
    for i, x in enumerate(x_order):
        for j, c in enumerate(cat_order):
            if (x, c) not in means.index:
                continue
            xc = i + (j - (n_cat - 1) / 2) * width
            pts = table[(table[x_col] == x) & (table[cat_col] == c)]
            if flips:
                _box(ax, pts['gain'].values, xc, width * 0.8, dark[c])
                _box(ax, -pts['loss'].values, xc, width * 0.8, lighter(dark[c]))
                _marker(ax, xc, means.loc[(x, c), 'acc_delta'], 'D', 'black', 4.5, 10)
            else:
                _box(ax, pts['acc_delta'].values, xc, width * 0.8, dark[c])
        if own is not None and x in own.index:
            if flips:
                _marker(ax, i, own.loc[x, 'gain'], 'o', OWN_COLOUR, 4.2, 11)
                _marker(ax, i, -own.loc[x, 'loss'], 'o', OWN_COLOUR, 4.2, 11)
                _marker(ax, i, own.loc[x, 'acc_delta'], 'D', OWN_COLOUR, 3.4, 11)  # smaller: a black one under it shows
            else:
                _marker(ax, i, own.loc[x, 'acc_delta'], 'o', OWN_COLOUR, 5, 11)

    if flips:  # symmetric y-axis, faint backgrounds for the two halves
        top = max(table['gain'].max(), table['loss'].max())
        if own is not None:
            top = max(top, own['gain'].max(), own['loss'].max())
        top = top * 1.08 + 0.02
        ax.set_ylim(-top, top)
        ax.axhspan(0, top, color='#16a34a', alpha=0.025, zorder=0)
        ax.axhspan(-top, 0, color='#dc2626', alpha=0.025, zorder=0)
    else:
        ax.margins(y=0.06)
    ax.set_xlim(-0.6, len(x_order) - 0.4)
    ax.axhline(0, color='black', linewidth=0.8, zorder=4)

    separators = []
    if group_by_domain:
        pos = 0
        for dom, members in DOMAIN_OF.items():
            n = sum(1 for d in x_order if d in members)
            if n == 0:
                continue
            if pos > 0:
                ax.axvline(pos - 0.5, color='gray', linewidth=0.6, linestyle=':')
            separators.append((dom, pos - 0.5 + n / 2))
            pos += n
    else:
        for k in range(1, len(x_order)):
            ax.axvline(k - 0.5, color='gray', linewidth=0.6, linestyle=':')

    ax.set_xticks(range(len(x_order)))
    if rotate_xlabels:
        ax.set_xticklabels(x_labels, rotation=rotate_xlabels, ha='right', rotation_mode='anchor')
    else:
        ax.set_xticklabels(x_labels)
    ax.tick_params(axis='both', length=2.5, width=0.6, pad=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color='#e5e7eb', linewidth=0.5)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(0.6)
    sns.despine(ax=ax)
    _legend(ax, flips, cat_order, dark, legend_title, legend_columns, own is not None)
    suptitle = None
    if SHOW_TITLES and title:
        suptitle = fig.suptitle(title + (' - flip rates' if flips else ''), fontsize=FONT + 2)
    labels = []
    if flips:  # FR+ next to the upper half, FR- next to the lower half (placed after the layout, below)
        labels = [ax.text(0, y, text, transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=FONT,
                          color=colour, fontweight='bold')
                  for y, text, colour in ((0.75, r'$\mathbf{FR^{+}}$', GAIN_COLOUR), (0.25, r'$\mathbf{FR^{-}}$', LOSS_COLOUR))]
    domain_names = [ax.text(xpos, 0, dom, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=FONT,
                            color='dimgray', fontweight='bold') for dom, xpos in separators]

    plt.tight_layout()
    _fit(fig, ax, labels, domain_names, suptitle)
    plt.savefig(out_png, dpi=300)
    plt.savefig(os.path.splitext(out_png)[0] + '.pdf')
    plt.close()
    print('Plot saved as', out_png, '(+ .pdf)')


def _place(fig, ax, labels, domain_names):
    """Positions that depend on the layout: FR+ / FR- a clear gap left of the y-axis numbers and the axis label
    left of those (so nothing overlaps whatever the numbers look like); domain names under the dataset names."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_axes = ax.transAxes.inverted()
    gap = 0.12 * fig.dpi  # inches -> pixels
    if labels:
        ticks_left = min(t.get_window_extent(r).x0 for t in ax.get_yticklabels() if t.get_text())
        for lab in labels:
            lab.set_x(to_axes.transform((ticks_left - gap, 0))[0])
        fig.canvas.draw()
        labels_left = min(lab.get_window_extent(r).x0 for lab in labels)
        ylab_width = ax.yaxis.label.get_window_extent(r).width
        ax.yaxis.set_label_coords(to_axes.transform((labels_left - 0.6 * gap - ylab_width / 2, 0))[0], 0.5)
    if domain_names:
        ticks_bottom = min(t.get_window_extent(r).y0 for t in ax.get_xticklabels() if t.get_text())
        y = to_axes.transform((0, ticks_bottom - 0.04 * fig.dpi))[1]
        for t in domain_names:
            t.set_y(y)


def _fit(fig, ax, labels, domain_names, suptitle=None, pad=0.03):
    """Moves the plot area so everything (labels, legend, names) fills the canvas exactly: the saved file is the
    figure size (7.16 in wide), so the text prints at its true size when included at the full text width."""
    width, height = fig.get_size_inches()
    for _ in range(6):
        _place(fig, ax, labels, domain_names)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        bb = ax.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())  # inches, legend and labels included
        top = height - pad if suptitle is None else suptitle.get_window_extent(r).y0 / fig.dpi - 0.06
        dx0, dx1 = pad - bb.x0, width - pad - bb.x1
        dy0, dy1 = pad - bb.y0, top - bb.y1
        if max(abs(dx0), abs(dx1), abs(dy0), abs(dy1)) < 0.004:
            break
        p = ax.get_position()
        ax.set_position([p.x0 + dx0 / width, p.y0 + dy0 / height,
                         p.width + (dx1 - dx0) / width, p.height + (dy1 - dy0) / height])
    _place(fig, ax, labels, domain_names)


def _legend(ax, flips, cat_order, dark, legend_title, legend_columns, has_own):
    def patch(c):
        return Patch(facecolor=dark[c], edgecolor='0.25', linewidth=0.5, label=c)

    def point(shape, colour, label, size=5):
        return Line2D([0], [0], marker=shape, color=colour, markeredgecolor='white', linestyle='', markersize=size,
                      label=label)

    markers = []
    if flips:
        markers.append(point('D', 'black', DIAMOND))
    if has_own:
        if flips:
            markers += [point('o', OWN_COLOUR, r'Own CoT: $\mathrm{FR}^{+}$, $\mathrm{FR}^{-}$'), point('D', OWN_COLOUR, r'Own CoT: $\Delta Acc$', 4)]
        else:
            markers.append(point('o', OWN_COLOUR, 'Own CoT', 5.5))

    if legend_columns:  # one column per group of categories, then one for the markers (blank-padded)
        columns = [[patch(c) for c in col if c in dark] for col in legend_columns]
        columns = [col for col in columns if col]
        if markers:
            columns.append(markers)
        rows = max(len(col) for col in columns)
        blank = Patch(facecolor='none', edgecolor='none', label='')
        handles = [h for col in columns for h in col + [blank] * (rows - len(col))]
        ncol = len(columns)
    else:
        handles = [patch(c) for c in cat_order] + markers
        ncol = min(len(handles), 5)
    ax.legend(handles=handles, title=legend_title, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=ncol,
              frameon=False, handlelength=1.4, columnspacing=1.2, borderaxespad=0.2)
