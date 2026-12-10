# Paper Fig. 7: Delta acc by CoT style, per domain, in two versions (paper_style.py):
#   figure5_extra_boss_invalid_wrong.png/.pdf        boxplot of Delta acc over the model pairs, as in the paper
#   figure5_extra_boss_flips_invalid_wrong.png/.pdf  the same pairs split into FR+ (up) and FR- (down)
#   figure5_extra_boss_invalid_wrong.csv             FR+, FR-, Delta acc and rows per pair
# Rows and grouping as the original fig5_style_sensitivity_v2_delta_lorena.py: others' CoTs only, styles 2, 3
# and 5, one unit per (domain, target, source, style). English CoTs only.
#   python3 fig_style.py ../cross_results_v8        (writes into the current folder)
import sys

import pandas as pd
import seaborn as sns

import paper_style as ps

STEM = 'figure5_extra_boss'
STYLE_NAME = {2: 'Style 2 (Logical)', 3: 'Style 3 (Analogical)', 5: 'Style 5 (Own style)'}
ORDER = list(STYLE_NAME.values())


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir)
    df = df[df['condition'] == 'cross'].copy()
    df['style_name'] = pd.to_numeric(df['style_idx'], errors='coerce').map(STYLE_NAME)
    table = ps.unit_table(df, ['domain', 'style_name', 'target_model_alias', 'source_model_alias'])
    ps.make_figure(table, STEM, 'domain', ps.DOMAINS, None, 'style_name', ORDER,
                   dict(zip(ORDER, sns.color_palette('Set1', len(ORDER)))), 'CoT Style',
                   r'Accuracy Delta ($\Delta Acc$)', title='Accuracy Delta by Style & Domain')


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8')
