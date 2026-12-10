# Fig. 2 per DATASET instead of per domain (reference figure, for us / GitHub - not in the paper).
# Same numbers, rules and look as fig2_baseline_self.py (it uses that script's arrow_plot and table):
#   black dot = accuracy without CoT, arrow head = accuracy with the model's own CoT,
#   number = proportion of answers that change; one band per dataset (Math datasets blue, Logic orange,
#   Code green; two shades per domain), models in the same order as Fig. 2.
# One run writes '_invalid_wrong' and '_valid_only' versions, plus a CSV with the plotted numbers.
import legacy_bridge
from fig2_baseline_self import arrow_plot, self_table

SHADES = {'Math': ['#ebf3fb', '#d9e8f6'], 'Logic': ['#fdf5ea', '#fae7cf'], 'Code': ['#eff7ee', '#dcefd9']}


def generate_by_dataset(data_dir='cross_results_v8', mode='invalid_wrong'):
    agg, table, models = self_table(data_dir, mode, 'dataset_name')
    agg.to_csv(legacy_bridge.out_name('figure2_baseline_self_by_dataset.csv', mode))
    present = set(agg.index.get_level_values(0))
    datasets = [d for d in legacy_bridge.DATASET_ORDER if d in present]
    datasets += sorted(present - set(datasets))  # anything unexpected goes last, not lost
    bands, seen = {}, {}
    for d in datasets:
        dom = legacy_bridge.get_domain(d)
        k = seen.get(dom, 0)
        bands[d] = SHADES.get(dom, ['#f2f2f2', '#e6e6e6'])[k % 2]
        seen[dom] = k + 1
    arrow_plot(table, datasets, models, bands, legacy_bridge.DATASET_DISPLAY,
               legacy_bridge.out_name('figure2_baseline_self_by_dataset.png', mode),
               title="Accuracy without CoT (dot) and with the model's own CoT (arrow head), per dataset; "
                     "number = share of answers that change" + legacy_bridge.title_suffix(mode))


if __name__ == "__main__":
    import sys
    for mode in legacy_bridge.MODES:
        generate_by_dataset(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8', mode)
