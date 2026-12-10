# Paper Fig. 9: own CoT vs. CoTs from other models, per target model, in two versions (paper_style.py):
#   figure8_self_vs_others_invalid_wrong.png/.pdf        box = Delta acc with other models' CoTs, red dot = own CoT
#   figure8_self_vs_others_flips_invalid_wrong.png/.pdf  boxes = FR+ (up) and FR- (down) with others' CoTs,
#        black diamond = their mean Delta acc; red dots = FR+ and FR- with the own CoT, red diamond = its Delta acc
#   figure8_self_vs_others_invalid_wrong.csv             FR+, FR-, Delta acc and rows per unit (+ 'Own CoT' lines)
# Rows and grouping as the original fig8_self_vs_others.py: the boxes are over one unit per (source, dataset)
# for each target; the own-CoT values pool all of the target's own-CoT rows (all datasets), as the original's
# red dot did. Targets in Table I order, display names. English CoTs only.
#   python3 fig_self_vs_others.py ../cross_results_v8        (writes into the current folder)
import sys

import legacy_bridge
import paper_style as ps

STEM = 'figure8_self_vs_others'
OTHERS = "Others' CoTs"


def generate(data_dir='cross_results_v8'):
    df = ps.load_rows(data_dir)
    df['target'] = df['target_model_alias'].map(legacy_bridge.display_name)
    is_self = df['target_model_alias'] == df['source_model_alias']
    others = df[~is_self].assign(cot=OTHERS)
    table = ps.unit_table(others, ['target', 'cot', 'source_model_alias', 'dataset_name'])
    own = ps.unit_table(df[is_self], ['target']).set_index('target')
    ps.make_figure(table, STEM, 'target', legacy_bridge.TARGET_ORDER_DISPLAY, None, 'cot', [OTHERS],
                   {OTHERS: 'lightblue'}, None, r'Increment of Accuracy with CoT ($\Delta Acc$)',
                   title='Variations produced by Own CoT vs. CoTs from other models', xlabel='Target Model',
                   rotate_xlabels=35, own=own)


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else 'cross_results_v8')
