# Paper Fig. 3: Delta acc by size asymmetry, per dataset (Math / Logic / Code), in two versions (paper_style.py):
#   figure2_acc_delta_v1_invalid_wrong.png/.pdf        boxplot of Delta acc over the model pairs, as in the paper
#   figure2_acc_delta_v1_flips_invalid_wrong.png/.pdf  the same pairs split into FR+ (up) and FR- (down)
#   figure2_acc_delta_v1_invalid_wrong.csv             FR+, FR-, Delta acc and rows per pair
# Rows and grouping as the original fig2_size_asymmetry_v1_delta.py: others' CoTs only, Large -> Small and
# Small -> Large pairs (same-size pairs left out), one unit per (dataset, target, source); English CoTs only.
#   python3 fig_size_asymmetry.py ../cross_results_v8        (writes into the current folder)
import sys

import seaborn as sns

import legacy_bridge
import paper_style as ps

STEM = 'figure2_acc_delta_v1'
DIRECTIONS = [r'Large $\rightarrow$ Small', r'Small $\rightarrow$ Large']


def size_direction(target, source):
    t, s = legacy_bridge.get_model_attributes(target)[1], legacy_bridge.get_model_attributes(source)[1]
    if s == 'Large' and t == 'Small':
        return DIRECTIONS[0]
    if s == 'Small' and t == 'Large':
        return DIRECTIONS[1]
    return None  # same size: left out, as in the original


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir)
    df = df[df['condition'] == 'cross'].copy()
    df['size_direction'] = [size_direction(t, s) for t, s in zip(df.target_model_alias, df.source_model_alias)]
    table = ps.unit_table(df, ['dataset_name', 'size_direction', 'target_model_alias', 'source_model_alias'])
    order = ps.domain_order(set(table['dataset_name']))
    ps.make_figure(table, STEM, 'dataset_name', order, [legacy_bridge.DATASET_DISPLAY.get(d, d) for d in order],
                   'size_direction', DIRECTIONS, dict(zip(DIRECTIONS, sns.color_palette('mako', len(DIRECTIONS)))),
                   'Injection Direction', r'Accuracy Delta ($\Delta Acc$)',
                   title='Accuracy Delta by Size Asymmetry (Per Dataset)', group_by_domain=True)


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8')
