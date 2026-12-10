"""Create public, identifier-free tables and vector figures from the locked V2 score output."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aie332.study import verified, write_json
from aie332.v2.design import ARCHITECTURES, BUDGETS, CHUNK, CONDITIONS, FAMILIES, PRIMARY, SEEDS, SOURCE_TYPES, V1_TYPES
from aie332.v2.policies import policy_keys
from aie332.v2.shards import ShardKey

ARCH_NAMES = ('ResNet-20', 'MobileNetV2-0.5')
DISPLAY = {'fixed': 'Fixed TTA', 'random': 'Expected random', 'entropy': 'Entropy rank',
           'confidence': 'Confidence rank', 'margin': 'Margin rank', 'benefit': 'Signed benefit'}
STUDY_GROUPS = {'all': 'All 75', 'new': 'New types (45)', 'v1_types': 'V1 types (20)', 'source': 'Source noise (10)'}


def parse_scoring(output):
    receipt = json.loads((output / 'task15-score-receipt.json').read_bytes())
    for name in ('inference-summary.json', 'descriptive-summary.json', 'chunk-counts.jsonl'):
        verified(output / name, receipt['outputs'][name])
    primary = json.loads((output / 'inference-summary.json').read_bytes())
    secondary = json.loads((output / 'descriptive-summary.json').read_bytes())
    matrix = {}
    for line in (output / 'chunk-counts.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        key = ShardKey(row['architecture'], row['seed'], row['condition'])
        if key in matrix or len(row['chunks']) != 60:
            raise ValueError('Missing chunks or duplicated steward condition')
        matrix[key] = row['chunks']
    if set(matrix) != {ShardKey(a, s, c) for a in ARCHITECTURES for s in SEEDS for c in CONDITIONS}:
        raise ValueError('Expected the full official matrix')
    return matrix, primary, secondary


def audit_chunk(chunk):
    policies = chunk['policies']
    if set(policies) != set(policy_keys()):
        raise ValueError('Unexpected policy matrix')
    baseline = policies['1_fixed']['correct_q4']
    for key, row in policies.items():
        accurate, helpful, harmful, selected = (row[field] for field in
            ('correct_q4', 'help_q4', 'harm_q4', 'selected_q4'))
        budget = int(key[0])
        if (row['passes'] != budget * CHUNK or row['budget_deviation'] != 0
                or accurate - baseline != helpful - harmful or not 0 <= accurate <= 4 * CHUNK
                or not 0 <= helpful <= 4 * CHUNK - baseline or not 0 <= harmful <= baseline
                or not 0 <= selected <= 4 * CHUNK or helpful + harmful > selected
                or (not key.endswith('_fixed') and selected != (budget - 1) * CHUNK)):
            raise ValueError(f'Invalid costs, selection count or flip identity: {key}')
    if sum(chunk['calibration']['count']) != CHUNK or len(chunk['calibration']['count']) != 10:
        raise ValueError('Unexpected calibration bin census')
    if max(chunk['oracle_correct'].values()) > CHUNK:
        raise ValueError('Invalid oracle accuracy')


def independently_check_primary(matrix, primary):
    positions = np.random.Generator(np.random.PCG64(20261211)).integers(60, size=(10_000, 60))
    for arch in ARCHITECTURES:
        counts = np.array([[sum(matrix[ShardKey(arch, seed, c)][j]['policies']['3_benefit']['correct_q4']
                                - matrix[ShardKey(arch, seed, c)][j]['policies']['3_entropy']['correct_q4']
                                for c in PRIMARY) for j in range(60)] for seed in SEEDS])
        denominator = 4 * CHUNK * 60 * len(PRIMARY)
        effects = counts.sum(axis=1) * 100 / denominator
        draws = counts.sum(axis=0)[positions].sum(axis=1) * 100 / (denominator * len(SEEDS))
        expected = primary['effects'][arch]
        for key, computed in [('seed_pp', effects), ('mean_pp', effects.mean()), ('sample_sd_pp', effects.std(ddof=1)),
                              ('ci95', np.quantile(draws, [.025, .975], method='linear')),
                              ('adjusted_ci97_5', np.quantile(draws, [.0125, .9875], method='linear'))]:
            np.testing.assert_allclose(computed, expected[key], atol=1e-11, rtol=0)
        if bool(expected['adjusted_ci97_5'][0] > 0) != expected['positive']:
            raise ValueError('Incorrect directional result flag')
    if all(row['positive'] for row in primary['effects'].values()) != primary['joint_positive']:
        raise ValueError('Incorrect two-backbone result flag')


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def stratum(name):
    if name in V1_TYPES:
        return 'v1_types'
    return 'source' if name in SOURCE_TYPES else 'new'


def ratio(n, d):
    return float(n / d) if d else None


def aggregate(matrix):
    results, reliability, events, oracle = [], [], [], []
    for key, chunks in sorted(matrix.items()):
        name, severity = key.condition.rsplit('-', 1)
        family = next(family for family, kinds in FAMILIES.items() if name in kinds)
        scope = dict(architecture=key.architecture, seed=key.seed, corruption=name,
                     severity=int(severity), family=family, stratum=stratum(name), images=7200)
        for chunk in chunks:
            audit_chunk(chunk)
        for policy in policy_keys():
            rows = [row['policies'][policy] for row in chunks]
            correct, help_count, harm_count, selected, passes = [sum(row[field] for row in rows) for field in
                ('correct_q4', 'help_q4', 'harm_q4', 'selected_q4', 'passes')]
            neg = sum(row['negative_selected'] or 0 for row in rows) if policy.endswith('_benefit') else None
            ties = sum(row['tied_boundary'] is True for row in rows) if rows[0]['tied_boundary'] is not None else None
            results.append(dict(**scope, budget=int(policy[0]), policy=policy[2:],
                correct_q4=correct, helpful_q4=help_count, harmful_q4=harm_count, selected_q4=selected,
                accuracy_pct=correct / 288, helpful_pct=help_count / 288, harmful_pct=harm_count / 288,
                per_selected_help=ratio(help_count, selected), per_selected_harm=ratio(harm_count, selected),
                selected_negative=neg, selected_negative_fraction=ratio(4 * neg, selected) if neg is not None else None,
                tied_chunks=ties, logical_passes=passes, budget_deviation=passes - 7200 * int(policy[0]),
                max_abs_chunk_deviation=max(abs(row['budget_deviation']) for row in rows)))
        calibration = [row['calibration'] for row in chunks]
        for i in range(10):
            n = sum(row['count'][i] for row in calibration)
            score = math.fsum(row['score_sum'][i] for row in calibration)
            outcome = sum(row['outcome_sum'][i] for row in calibration)
            reliability.append(dict(**scope, bin=i, lower=(i - 5) / 5, upper=(i - 4) / 5, count=n,
                score_sum=score, outcome_sum=outcome, mean_prediction=ratio(score, n), mean_outcome=ratio(outcome, n)))
        for i, event in enumerate(('help', 'harm')):
            n = sum(row['event_count'][i] for row in calibration)
            brier = math.fsum(row['brier_sum'][i] for row in calibration)
            events.append(dict(**scope, event=event, count=n, brier_sum=brier, prevalence=n / 7200, brier=brier / 7200))
        for b in BUDGETS:
            correct = sum(row['oracle_correct'][str(b)] for row in chunks)
            oracle.append(dict(**scope, budget=b, correct=correct, accuracy_pct=correct / 72))
    return results, reliability, events, oracle


def contrasts(results):
    cells = {(r['architecture'], r['seed'], r['corruption'], r['severity'], r['budget'], r['policy']): r for r in results}
    output = []
    for k, row in cells.items():
        b = row['budget']
        if b not in (2, 3, 4) or row['policy'] != 'benefit':
            continue
        alternatives = ('fixed', 'entropy', 'random', 'confidence', 'margin')
        if b == 3:
            alternatives += ('help_only', 'entropy_only')
        for method in alternatives:
            other = cells[(*k[:-1], method)]
            differences = [(row[field + '_q4'] - other[field + '_q4']) / 288
                           for field in ('correct', 'helpful', 'harmful')]
            if abs(differences[0] - differences[1] + differences[2]) > 1e-12:
                raise ValueError('Helpful minus harmful does not match the paired gain')
            output.append({k: row[k] for k in ('architecture', 'seed', 'corruption', 'severity', 'family', 'stratum', 'budget')}
                          | dict(comparator=method, accuracy_gain_pp=differences[0],
                                 help_gain_pp=differences[1], harm_gain_pp=differences[2]))
    return output


def figures(output, primary, secondary, gains, reliability, oracle):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 8.5, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})

    def save(figure, name):
        figure.savefig(output / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None}, bbox_inches='tight')
        plt.close(figure)

    fig, ax = plt.subplots(figsize=(5.8, 1.9), layout='constrained')
    for i, arch in enumerate(ARCHITECTURES):
        result = primary['effects'][arch]
        ax.hlines(i, *result['adjusted_ci97_5'], color='#577581', lw=2, label='Adjusted 97.5% CI' if i == 0 else None)
        ax.hlines(i, *result['ci95'], color='#17506b', lw=4, label='95% CI' if i == 0 else None)
        ax.scatter(result['seed_pp'], [i] * 3, facecolors='white', edgecolors='#17506b',
                   linewidths=.8, s=20, zorder=3, label='Individual seeds' if i == 0 else None)
        ax.scatter(result['mean_pp'], i, marker='D', color='#b14f21', s=23, zorder=4, label='Seed mean' if i == 0 else None)
    ax.axvline(0, color='0.30', ls=':', lw=0.8)
    ax.set(yticks=range(2), yticklabels=ARCH_NAMES, xlabel='Signed benefit minus entropy rank (percentage points)', ylim=(1.5, -.5))
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.4), ncol=4, frameon=False, fontsize=7)
    save(fig, 'primary-intervals')

    fig, axes = plt.subplots(2, 4, figsize=(9.0, 4.35), layout='constrained')
    colors = ('#444444', '#808080', '#17506b', '#237950', '#763983', '#b14f21')
    markers = ('s', 'x', '^', 'v', '+', 'o')
    for i, arch in enumerate(ARCHITECTURES):
        for j, (group, title) in enumerate(STUDY_GROUPS.items()):
            ax = axes[i, j]
            values = secondary[arch][group]['accuracy_pct']
            for idx, (policy, display) in enumerate(DISPLAY.items()):
                ax.plot(BUDGETS, [values[f'{b}_{policy}' if b in (2, 3, 4) else f'{b}_fixed']['mean']
                                 for b in BUDGETS], color=colors[idx], label=display, marker=markers[idx], ms=3,
                        ls=('--' if idx in (1, 3, 4) else '-'), lw=1.2)
            if i == 0:
                ax.set_title(title)
            ax.set(xticks=BUDGETS, ylabel=f'{ARCH_NAMES[i]} accuracy (%)' if j == 0 else None,
                   xlabel='Logical passes / image' if i == 1 else None)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=6, frameon=False, fontsize=8)
    save(fig, 'budget-accuracy')

    fig, axes = plt.subplots(2, 3, figsize=(8.6, 6.3), layout='constrained', sharey=True)
    types = tuple(k for members in FAMILIES.values() for k in members)
    cells = {(a, c, s): [r for r in gains if r['architecture'] == a and r['corruption'] == c and r['severity'] == s
                         and r['budget'] == 3 and r['comparator'] == 'entropy']
             for a in ARCHITECTURES for c in types for s in BUDGETS}
    quantities = ('accuracy_gain_pp', 'help_gain_pp', 'harm_gain_pp')
    heat = np.array([[[[np.mean([r[q] for r in cells[a, c, s]]) for s in BUDGETS] for c in types]
                       for q in quantities] for a in ARCHITECTURES])
    bound = max(0.01, np.abs(heat).max())
    for i, arch in enumerate(ARCH_NAMES):
        for j, label in enumerate(('Accuracy', 'Helpful flips', 'Harmful flips')):
            ax = axes[i, j]
            img = ax.pcolormesh(heat[i, j], cmap='RdBu_r', vmin=-bound, vmax=bound, rasterized=False)
            ticks = np.arange(15) + .5
            ax.set(title=f'{label}\n{arch}', xticks=ticks[:5], xticklabels=BUDGETS, xlabel='Severity',
                   yticks=ticks, yticklabels=[k.replace('_', ' ') for k in types], ylim=(15, 0))
            ax.tick_params(axis='y', length=0, labelsize=7)
            for line in (3, 7, 11):
                ax.axhline(line, color='0.25', lw=.55)
    colorbar = fig.colorbar(img, ax=axes, label='Signed benefit minus entropy (pp)', shrink=.75)
    colorbar.solids.set_rasterized(False)
    save(fig, 'corruption-and-flips')

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.8), layout='constrained')
    for i, arch in enumerate(ARCHITECTURES):
        ax = axes[i, 0]
        bins = [[r for r in reliability if r['architecture'] == arch and r['bin'] == b] for b in range(10)]
        values = [(sum(r['score_sum'] for r in rows) / n, sum(r['outcome_sum'] for r in rows) / n, n)
                  for rows in bins if (n := sum(r['count'] for r in rows))]
        x, y, size = zip(*values)
        ax.plot((-1, 1), (-1, 1), color='0.5', ls=':', lw=.8)
        ax.scatter(x, y, s=9 + 30 * np.asarray(size) / max(size), color='#17506b')
        ax.set(title=ARCH_NAMES[i], xlabel='Mean predicted signed benefit', ylabel='Mean observed signed outcome',
               xlim=(-1, 1), ylim=(-1, 1))
        ax = axes[i, 1]
        ax.plot(BUDGETS, [np.mean([r['accuracy_pct'] for r in oracle if r['architecture'] == arch and r['budget'] == b])
                         for b in BUDGETS], 'd--', color='#17506b', label='Label-only oracle', ms=3)
        values = secondary[arch]['all']['accuracy_pct']
        ax.plot(BUDGETS, [values[f'{b}_benefit' if b in (2, 3, 4) else f'{b}_fixed']['mean'] for b in BUDGETS],
                'o-', color='#b14f21', label='Signed benefit', ms=3)
        ax.set(title=ARCH_NAMES[i], xticks=BUDGETS, xlabel='Logical passes / image', ylabel='Accuracy (%)')
        ax.legend(frameon=False, fontsize=7)
    save(fig, 'calibration-and-headroom')


def write_results(output, primary, secondary, performance, gains, events, oracle, evidence):
    def interval(bounds):
        return f'[{bounds[0]:+.4f}, {bounds[1]:+.4f}]'

    out = ['# V2 locked evaluation results', '',
           'The primary contrasts compare signed-benefit and entropy ranking at exactly three logical passes '
           'per image on the 45 registered new-corruption conditions. All effects and intervals are in percentage points.',
           '', '| Backbone | Seed 17 | Seed 41 | Seed 83 | Mean | Sample SD | Paired 95% CI | Adjusted 97.5% CI |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for arch, name in zip(ARCHITECTURES, ARCH_NAMES, strict=True):
        row = primary['effects'][arch]
        effects = ' | '.join(f'{v:+.4f}' for v in row['seed_pp'])
        out.append(f"| {name} | {effects} | {row['mean_pp']:+.4f} | {row['sample_sd_pp']:.4f} | "
                   f"{interval(row['ci95'])} | {interval(row['adjusted_ci97_5'])} |")
    out.append('')
    for arch, name in zip(ARCHITECTURES, ARCH_NAMES, strict=True):
        row = primary['effects'][arch]
        if row['positive']:
            outcome = 'The adjusted interval supports an accuracy gain over entropy rank.'
        elif row['adjusted_ci97_5'][1] < 0:
            outcome = 'The adjusted interval indicates lower accuracy than entropy rank.'
        else:
            outcome = 'The adjusted interval includes zero. The data leave both the size and direction of the effect uncertain.'
        out.append(f'**{name}.** {outcome}')
        out.append('')
    out += ['The registered two-backbone claim is supported.' if primary['joint_positive']
            else 'The registered two-backbone claim is unsupported.', '',
            'The paired percentile intervals use 10,000 draws of 60 shared chunk positions with replacement. '
            'The 97.5% intervals use the Bonferroni adjustment for the two registered contrasts. '
            'These intervals describe ID-chunk variation conditional on the trained models, predictors, '
            'frozen chunk rule and registered corruption conditions. Sample standard deviations describe the three observed seeds.',
            '', '## Descriptive accuracy and matched comparators', '',
            'The table reports new-type cross-seed mean accuracies at budget three. The full set of paired '
            'secondary and ablation effects, their per-seed effects and sample standard deviations are in '
            '[the secondary results](secondary.json). This includes all budgets, the four standard families, the '
            'source-noise stratum, the previously evaluated types and the two severity subsets of those types.', '',
            '| Backbone | Signed | Entropy | Fixed-three | Expected random | Confidence | Margin | Help only | Entropy features only |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    names = ('benefit', 'entropy', 'fixed', 'random', 'confidence', 'margin', 'help_only', 'entropy_only')
    for arch, name in zip(ARCHITECTURES, ARCH_NAMES, strict=True):
        values = secondary[arch]['new']['accuracy_pct']
        out.append(f"| {name} | " + ' | '.join(f"{values[f'3_{key}']['mean']:.4f}%" for key in names) + ' |')
    out += ['', '## Flips, calibration and oracle headroom', '',
            'Across each backbone’s new-type conditions, percentages below weight every seed, condition and ID equally. '
            'The selected denominator for each ranked policy is exactly half the matched evaluations. The '
            '[policy table](condition-policies.csv) reports counts in quarter units so the analytic random expectation '
            'is exact and shows the selected denominator for every policy. [Calibration bins](calibration-bins.csv) '
            'include their sample counts. [Event diagnostics](calibration-events.csv) record prevalence and Brier scores. '
            'The [oracle](oracle-headroom.csv) uses labels to rank signed outcomes inside the same chunks and is only a ceiling diagnostic.', '',
            '| Backbone | Signed helpful / harmful | Entropy helpful / harmful | Help / harm Brier scores | Oracle minus signed (pp) |',
            '| --- | ---: | ---: | ---: | ---: |']
    for arch, name in zip(ARCHITECTURES, ARCH_NAMES, strict=True):
        policy = [[r for r in performance if r['architecture'] == arch and r['stratum'] == 'new'
                   and r['policy'] == key and r['budget'] == 3] for key in ('benefit', 'entropy')]
        flip_cells = [' / '.join(f"{np.mean([r[f'{key}_pct'] for r in rows]):.4f}%" for key in ('helpful', 'harmful'))
                      for rows in policy]
        observed = [np.mean([r['brier'] for r in events if r['architecture'] == arch and r['stratum'] == 'new'
                             and r['event'] == e]) for e in ('help', 'harm')]
        ceiling = np.mean([r['accuracy_pct'] for r in oracle if r['architecture'] == arch
                           and r['stratum'] == 'new' and r['budget'] == 3])
        gain = ceiling - secondary[arch]['new']['accuracy_pct']['3_benefit']['mean']
        out.append(f'| {name} | {flip_cells[0]} | {flip_cells[1]} | {observed[0]:.6f} / {observed[1]:.6f} | {gain:.4f} |')
    out += ['', '### Corruption and severity extremes', '',
            'Each range uses the 75 corruption-by-severity estimates averaged across the three seeds at budget three. '
            'All cells, including negative and null estimates and separate helpful and harmful differences, appear in '
            '[the condition contrasts](condition-contrasts.csv).', '']
    for arch, name in zip(ARCHITECTURES, ARCH_NAMES, strict=True):
        rows = [r for r in gains if r['architecture'] == arch and r['budget'] == 3 and r['comparator'] == 'entropy']
        by_condition = {(c, s): np.mean([r['accuracy_gain_pp'] for r in rows if r['corruption'] == c and r['severity'] == s])
                        for c, s in {(r['corruption'], r['severity']) for r in rows}}
        low, *_, high = sorted(by_condition, key=lambda k: (by_condition[k], k))
        out.append(f'- {name} ranged from {by_condition[low]:+.4f} pp ({low[0].replace("_", " ")}, severity {low[1]}) '
                   f'to {by_condition[high]:+.4f} pp ({high[0].replace("_", " ")}, severity {high[1]}).')
    out += ['', '## Compute and integrity', '',
            'Every recorded policy budget had zero signed and absolute deviation in each of the 27,000 scored chunks. '
            'At budget three, each policy uses 360 logical passes per chunk and 9,720,000 logical passes across the '
            '450 condition shards. Endpoint policies share a single estimate. All policies were replayed from a common '
            'five-view cache. The logical policy costs do not measure latency or repeated physical computation.', '']
    if evidence:
        actual, planned = evidence['actual_forwards'], evidence['planned_forwards']
        measured = evidence.get('gpu_minutes')
        budget = (f'Kaggle account meters recorded {measured:.1f} GPU minutes'
                  if measured is not None else
                  f'The primary Kaggle account recorded {evidence["primary_gpu_minutes"]:.1f} GPU minutes. '
                  f'Including the collaborator reservation gives a conservative bound of '
                  f'{evidence["gpu_minutes_upper_bound"]:.1f} GPU minutes')
        out.append(f'The 450 verified condition seals account for {planned:,} cached image-view forwards. The notebook '
                   f'forward hooks recorded {actual:,} actual target forwards, including {actual - planned:,} extra '
                   f'forwards from incomplete attempts. {budget} against the 90-minute ceiling. '
                   '[Execution and integrity evidence](execution.json)')
        out.append('')
    out += ['## Vector figures', '',
            '- [Registered primary intervals](primary-intervals.pdf)',
            '- [Accuracy versus matched budget](budget-accuracy.pdf)',
            '- [Corruption-specific accuracy and flips](corruption-and-flips.pdf)',
            '- [Calibration and oracle headroom](calibration-and-headroom.pdf)', '',
            'The experiment evaluates a duplicate-screened independent ID slice within CIFAR-10-C and compares '
            'three observed seeds for each of two backbones. The study cannot establish generalization beyond '
            'the measured conditions, or wall-clock performance in an online deployment.', '']
    (output / 'RESULTS.md').write_text('\n'.join(out), encoding='utf-8')


def execution_evidence(scoring, work):
    root = work / 'matrix-upload'
    matrix = json.loads((root / 'task15-matrix.json').read_bytes())
    proof = json.loads((work / 'out-aie332-t15-seal-verifier' / 'task15-verified-matrix.json').read_bytes())
    score = json.loads((scoring / 'task15-score-receipt.json').read_bytes())
    meter = [json.loads(line) for line in (work / 'gpu-meter.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    if (matrix['seals_sha256'] != proof['seals_sha256'] or proof['conditions_verified'] != 450
            or proof['lock_sha256'] != score['lock_sha256'] or matrix['lock_sha256'] != score['lock_sha256']
            or matrix['planned_forwards'] != proof['forwards_verified'] or proof['forwards_verified'] != 16_200_000
            or matrix['actual_forwards'] < matrix['planned_forwards'] or meter[-1]['stage'] != 'Score'
            or not 0 <= meter[-1]['task_minutes'] <= 90):
        raise ValueError('Execution evidence does not describe this complete scored experiment')
    evidence = {name: matrix[name] for name in ('lock_sha256', 'seals_sha256', 'planned_forwards', 'actual_forwards', 'segments')} | {
        'independent_replay': proof, 'score_receipt': score, 'gpu_meter': meter, 'gpu_minutes': meter[-1]['task_minutes']}
    assignment = work / 'collaboration.json'
    if assignment.is_file():
        from task15_collaboration import contract, peer_minutes

        registration = contract(assignment)
        primary_minutes = evidence['gpu_minutes']
        reservation = registration['peer_reserve_minutes']
        if meter[-1].get('peer_reserve_minutes') != reservation or primary_minutes + reservation > 90:
            raise ValueError('Combined reservations exceed the registered GPU ceiling')
        evidence.update(primary_gpu_minutes=primary_minutes, peer_reserve_minutes=reservation,
                        gpu_minutes=None, gpu_minutes_upper_bound=primary_minutes + reservation)
        peer_meter = work / 'peer-gpu-meter.json'
        if not peer_meter.is_file():
            peer_meter = work / 'peer-package' / 'peer-gpu-meter.json'
        if peer_meter.is_file():
            actual = peer_minutes(peer_meter, registration)
            evidence.update(peer_gpu_minutes=actual, gpu_minutes=round(primary_minutes + actual, 6))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scoring', type=Path, required=True)
    parser.add_argument('--work', type=Path, help='Private run directory with the verified execution receipts')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    matrix, primary, secondary = parse_scoring(args.scoring)
    independently_check_primary(matrix, primary)
    performance, reliability, events, oracle = aggregate(matrix)
    gains = contrasts(performance)
    work = args.work
    if work is None and (args.scoring.parent / 'gpu-meter.jsonl').is_file():
        work = args.scoring.parent
    evidence = execution_evidence(args.scoring, work) if work else None
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / 'aggregate'
        stage.mkdir()
        for name, rows in (('condition-policies', performance), ('condition-contrasts', gains), ('calibration-bins', reliability),
                           ('calibration-events', events), ('oracle-headroom', oracle)):
            table(stage / f'{name}.csv', rows)
        write_json(stage / 'primary.json', primary)
        write_json(stage / 'secondary.json', secondary)
        if evidence:
            write_json(stage / 'execution.json', evidence)
        figures(stage, primary, secondary, gains, reliability, oracle)
        write_results(stage, primary, secondary, performance, gains, events, oracle, evidence)
        stage.rename(args.output)
    print('Verified 450 conditions and 27,000 chunks; regenerated registered inference and wrote aggregate evidence.')


if __name__ == '__main__':
    main()
