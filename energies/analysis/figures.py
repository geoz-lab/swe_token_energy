"""Build manuscript figures, exact table rows and manuscript statistics from CSV."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'figures'; TAB=ROOT/'data/manuscript_values'
TAB.mkdir(parents=True, exist_ok=True)
def read(path):return list(csv.DictReader((ROOT/'data'/path).open()))
def med(rows,key):return np.median([float(r[key]) for r in rows])
def export(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.025,metadata={"Creator":"From Tokens to Carbon", "CreationDate":None});plt.close(fig)
def rows(name,data):
    (TAB/name).write_text('\n'.join(' & '.join(map(str,r))+r' \\' for r in data)+'\n')
def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
workload=[r for r in read('work/quarterly_rates.csv') if float(r['delegation'])==.5]
survey={r['category']:r for r in workload if r['profile']=='IC'}
work_rows=[]
for senior in (r for r in workload if r['profile']=='Review-heavy'):
    category=senior['category']
    ic=survey[category]
    hours=', '.join(f"{float(senior['hours_'+key]):g}" for key in ('min','mode','max'))
    shares=[esc(f"{float(r['paid_share']):.0%}") for r in (ic,senior)]
    work_rows.append([category,*shares,hours,f"{float(senior['mean_attempts']):.2f}"])
rows('workload.txt',work_rows)
AGENTS=[r for r in read('agents/attempts.csv') if r['matched']=='1']; BLOCKS=read('gpu/blocks.csv'); REQUESTS=read('gpu/requests.csv')
S = read('simulation/scenarios.csv')
STYLE = json.loads((Path(__file__).with_name('style.json')).read_text())
INK, MUTED, RULE, STRIPE = (STYLE[k] for k in ('ink', 'muted', 'rule', 'stripe'))
BLUE, TEAL, ORANGE, VIOLET = (STYLE[k] for k in ('blue', 'teal', 'orange', 'violet'))
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.8, 'pdf.fonttype': 42,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False,
})


def canvas(height, width=389):
    '''Draw in points at approximately the final width in the Energies template.'''
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis('off')
    return fig, ax


def plot_workflow():
    fig, ax = canvas(100)
    step = 0
    dx = 389 / sum(len(group['steps']) for group in STYLE['workflow'])
    for group in STYLE['workflow']:
        color = STYLE[group['color']]
        width = dx * len(group['steps'])
        ax.add_patch(plt.Rectangle((step * dx + .8, 0), width - 1.6, 19,
                                   facecolor=color, edgecolor='none'))
        ax.text(step * dx + width / 2, 9.6, group['title'], ha='center', va='center',
                fontsize=8.5, weight='bold', color='white')
        for title, unit, source in group['steps']:
            source = '\n'.join(source.rsplit(' ', 1))
            unit = unit.replace('Input, output', 'Input,\noutput')
            x = (step + .5) * dx
            ax.add_patch(plt.Rectangle((step * dx + .8, 20.6), dx - 1.6, 79.4,
                                       facecolor=group['tint'], edgecolor='none'))
            for y, label, size, ink, weight in (
                (30, str(step + 1), 8.4, color, 'bold'), (42, title, 8.45, color, 'bold'),
                (61, unit, 8.1, INK, 'normal'), (84, source, 8.15, MUTED, 'normal')
            ):
                ax.text(x, y, label, va='center', ha='center', fontsize=size, color=ink, weight=weight)
            step += 1
    export(fig, 'figure1_workflow')


plot_workflow()
endpoint_names={
    'gpt-6.2-astra':'GPT-6.2 Astra', 'gpt-6.2-sol':'GPT-6.2 Sol', 'gpt-5.6-sol':'GPT-5.6 Sol',
    'claude-opus-5-5':'Claude Opus 5.5', 'claude-fable-5-2':'Claude Fable 5.2',
    'claude-sonnet-5-5':'Claude Sonnet 5.5', 'claude-haiku-5-5':'Claude Haiku 5.5',
    'gemini-4-carbon':'Gemini 4 Carbon', 'gemini-4-neon':'Gemini 4 Neon', 'gemini-4-hydrogen':'Gemini 4 Hydrogen',
}
if set(endpoint_names)!={r['model'] for r in AGENTS}:
    raise ValueError('The matched observations differ from the registered endpoint panel')
AGENT_SERIES = (('Verified', BLUE, 'o'), ('Lancer', ORANGE, 'D'))


def plot_attempts():
    '''Keep the observations and the adjacent API-time columns in Table 1 order.'''
    fig, ax = canvas(281)
    x0, x1 = 92, 290
    bottom = 250
    # log10(1 + tokens) includes true zero counts and preserves their separation.
    max_tokens = max(int(r['output']) for r in AGENTS if r['status'] == 'complete')
    def position(n):
        return x0 + np.log10(1 + np.asarray(n)) * (x1 - x0) / np.log10(1 + max_tokens)

    ax.text(1, 17, 'Endpoint', weight='bold', va='center')
    ax.text((x0 + x1) / 2, 17, 'Median and interquartile range', ha='center', va='center', weight='bold')
    ax.text(342, 7, 'Median API time (s)', weight='bold', fontsize=8.35, va='center', ha='center')
    for j, (suite, color, marker) in enumerate(AGENT_SERIES):
        center = 316 + 50 * j
        ax.plot(center - 19, 22, marker=marker, ms=5.4, color=color)
        ax.text(center + 4.5, 22, suite, ha='center', va='center', weight='bold', color=color, fontsize=8.05)

    for tick in (0, 3, 10, 30, 100, 300, 1000, 10000):
        x = position(tick)
        ax.vlines(x, 30, bottom, color=RULE, lw=.65, zorder=-1)
        ax.text(x, bottom + 10, f'{tick:,}', fontsize=8.15, va='center', ha='center', color=MUTED)
    ax.text((x0 + x1) / 2, bottom + 25, 'Generated tokens per attempt',
            ha='center', va='center', fontsize=8.5)

    matrix = []
    rng = np.random.default_rng(9)
    explicit = {r['requested']: int(r['success']) for r in read('agents/endpoint_scoring.csv')
                if r['rule'] == 'explicit'}
    row_height = (bottom - 30) / len(endpoint_names)
    for i, (model, name) in enumerate(endpoint_names.items()):
        y = 30 + (i + .5) * row_height
        if i % 2 == 0:
            ax.axhspan(y - row_height / 2, y + row_height / 2, facecolor=STRIPE, zorder=-2)
        ax.text(1, y, name, va='center', fontsize=8.3)
        line = [name, sum(int(r['calls']) for r in AGENTS if r['model'] == model)]
        for j, (suite, color, marker) in enumerate(AGENT_SERIES):
            data = [r for r in AGENTS if r['model'] == model and r['suite'] == suite
                    and r['status'] == 'complete']
            if not data:
                line.extend(['--'] * 3)
                continue
            output = np.array([int(r['output']) for r in data])
            lane = y + (j - .5) * 9.6
            jitter = rng.uniform(-2.15, 2.15, len(data))
            if np.count_nonzero(output == 0) == 2:
                jitter[output == 0] = [-2, 2]
            ax.scatter(position(output), lane + jitter, s=13 if j == 0 else 8,
                       alpha=.55 if j == 0 else .36, color=color, linewidths=0)
            low, mid, high = position(np.quantile(output, [.25, .50, .75]))
            ax.plot([low, high], [lane, lane], color=color, lw=1.65, solid_capstyle='butt')
            ax.plot(mid, lane, marker=marker, ms=5.8, color=color, mec='white', mew=.6)
            ax.text(333 + 50 * j, y, f"{med(data, 'seconds'):.1f}", color=INK,
                    ha='right', va='center', fontsize=8.55)
            passed = sum(int(r['accepted']) for r in data)
            outcome = f'{passed}/{len(data)}' if suite == 'Verified' else f'{passed} / {explicit[model]}'
            line.extend([outcome, f"{med(data, 'input') / 1000:.1f}", f"{med(data, 'output') / 1000:.2f}"])
        matrix.append(line)
    export(fig, 'figure2_agents')
    rows('agents.txt', matrix)


plot_attempts()
def ident(r):
    if '7B' in r['model']:return 'Qwen 7B FP16' if r['stack'].startswith('FP16') else 'Qwen 7B vLLM'
    if 'Qwen' in r['model']:return 'Qwen 30B vLLM'
    if 'Devstral' in r['model']:return 'Devstral 24B vLLM'
    return 'GPT-OSS 20B vLLM'
GPU_NAMES = ('V100', 'A40', 'L40S', 'A100', 'H100', 'H200')
# Text offsets in points. Only labels move, the points retain their measured coordinates.
SERVING = (
    ('Qwen 7B FP16', BLUE, 'D', {
        'V100': (8, -4), 'A40': (8, 4), 'L40S': (0, 13), 'A100': (9, -3),
        'H100': (9, -4), 'H200': (-2, -15)}),
    ('Qwen 7B vLLM', TEAL, 'o', {
        'A40': (8, -4), 'L40S': (7, -5), 'A100': (8, 1),
        'H100': (7, 7), 'H200': (-8, 1)}),
    ('Qwen 30B vLLM', ORANGE, 's', {
        'A100': (8, -6), 'H100': (-1, 12), 'H200': (-8, 1)}),
    ('GPT-OSS 20B vLLM', VIOLET, '^', {
        'A40': (7, 5), 'L40S': (1, 14), 'A100': (9, 0),
        'H100': (0, 14), 'H200': (8, -5)}),
    ('Devstral 24B vLLM', INK, 'P', {
        'A100': (-8, 6), 'H100': (8, 5), 'H200': (-8, 1)}),
)


def plot_serving():
    fig = plt.figure(figsize=(390 / 72, 258 / 72))
    ax = fig.add_axes([.101, .146, .89, .841])
    ax.set(xscale='log', yscale='log', xlim=(2.45, 64), ylim=(.87, 15.5),
           xlabel='Time per token after the first token (ms)',
           ylabel='GPU energy per generated token (J)')
    for axis, ticks in ((ax.xaxis, [3, 5, 8, 10, 15, 20, 30, 40, 50]),
                        (ax.yaxis, [1, 1.5, 2, 3, 5, 8, 10, 12])):
        axis.set_ticks(ticks, labels=[str(tick) for tick in ticks])
        axis.set_minor_locator(NullLocator())
    ax.tick_params(axis='both', labelsize=8.35, length=3, pad=4, width=.7)
    ax.set_axisbelow(True)
    ax.grid(color=RULE, lw=.6)
    ax.spines[['left', 'bottom']].set_linewidth(.7)
    ax.xaxis.labelpad = 6
    ax.yaxis.labelpad = 6

    gpu_table, handles = [], []
    for label, color, marker, offsets in SERVING:
        handles.append(Line2D([], [], marker=marker, ls='none', color=color,
                              markersize=6.8, label=label))
        for gpu in GPU_NAMES:
            data = [r for r in BLOCKS if ident(r) == label and r['family'] == gpu]
            if not data:
                continue
            records = [r for r in REQUESTS if ident(r) == label and r['family'] == gpu]
            ms, joules = med(data, 'postfirst_ms'), med(data, 'j_per_generated')
            ax.plot(ms, joules, marker=marker, color=color, ms=7.4, mec='white', mew=.7)
            dx, dy = offsets.get(gpu, (8, 0))
            ax.annotate(gpu, (ms, joules), xytext=(dx, dy), textcoords='offset points',
                        ha='center' if abs(dx) <= 5 else ('left' if dx > 0 else 'right'),
                        va='center', color=INK, fontsize=8.15,
                        bbox=dict(fc='white', ec='none', pad=.45),
                        arrowprops=dict(arrowstyle='-', lw=.65, color=MUTED,
                                        shrinkA=0, shrinkB=4.4) if abs(dy) >= 11 else None)
            device = data[0]['device'].replace('NVIDIA ', '').replace('Tesla ', '')
            gpu_table.append([label, device, len(records), f"{med(records, 'ttft_s'):.3f}",
                              f'{ms:.2f}', f'{joules:.2f}'])
    ax.legend(handles=handles, loc='upper left', title='Model and runtime',
              title_fontproperties={'weight': 'bold', 'size': 8.7}, fontsize=8.5,
              framealpha=1, facecolor='white', edgecolor='none', alignment='left',
              labelspacing=.59, handlelength=1.1, handletextpad=.65, borderpad=.8)
    export(fig, 'figure3_gpu')
    rows('gpu.txt', gpu_table)


plot_serving()
def metric(case,key):return next(r for r in S if r['case']==case and r['measure']==key)

# Each interval is normalized to the same reference within its row.
STAGES = (
    ('targeted_hours',  'Delegated work (h)',       1, '.1f'),
    ('attempts',        'Attempts',                 1, '.0f'),
    ('input_tokens',    'Input tokens',             1, ',.0f'),
    ('gpu_equiv_hours', 'Equiv. GPU time (s)',   3600, '.1f'),
    ('facility_kwh',    'Facility electricity (Wh)', 1000, '.2f'),
    ('grid_kg_per_kwh', 'Grid factor (g CO₂/kWh)', 1000, '.0f'),
    ('kg_co2',          'Direct CO₂ (g)',        1000, '.2f'),
)
DELEGATION = (
    (30, BLUE, 'o', (0, (3.2, 1.8))),
    (50, TEAL, 'D', 'solid'),
    (70, ORANGE, '^', (0, (5, 1.6, 1, 1.6))),
)


def quantiles(case, key):
    record = metric(case, key)
    return np.array([float(record[k]) for k in ('p10', 'median', 'p90')])


def plot_quarterly_stages():
    fig, ax = plt.subplots(figsize=(389 / 72, 272 / 72))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(-2.44, 5.52), ylim=(-1.43, 7.55))
    ax.axis('off')
    ax.text(-2.41, 7, 'Quarterly measure', color=INK, weight='bold', va='center')
    ax.text(1.25, 7, 'Median and P10–P90', color=INK, weight='bold', ha='center', va='center')
    ax.text(4.13, 7.32, 'Median by delegation share', color=INK, weight='bold',
            ha='center', va='center', fontsize=8.35)
    for i, (_, label, _, _) in enumerate(STAGES):
        y = 6 - i
        if i % 2 == 0:
            ax.axhspan(y - .5, y + .5, facecolor=STRIPE, zorder=-2)
        ax.text(-2.41, y, str(i + 1), color=MUTED, va='center', fontsize=8.15)
        ax.text(-2.23, y, label, color=INK, va='center', fontsize=8.35)
    for tick in np.arange(0, 2.6, .5):
        ax.vlines(tick, -.5, 6.5, color='#8FA6B1' if tick == 1 else RULE,
                  lw=.9 if tick == 1 else .55, zorder=-1)
        ax.text(tick, -.75, f'{tick:g}×', color=MUTED, ha='center', va='center', fontsize=8.15)
    for j, (pct, color, marker, style) in enumerate(DELEGATION):
        col = 3.27 + j * .88
        ax.plot(col - .28, 6.82, marker=marker, ms=5.4, color=color)
        ax.text(col + .09, 6.82, f'{pct}%', ha='center', va='center', color=color,
                weight='bold', fontsize=8.35)
        for i, (key, _, factor, fmt) in enumerate(STAGES):
            values = quantiles(f'Review-heavy {pct}%', key)
            baseline = float(metric('Review-heavy 50%', key)['median'])
            low, mid, high = values / baseline
            y = 6 - i + (1 - j) * .29
            if high > low:
                ax.plot([low, high], [y, y], ls=style, lw=1.4, color=color)
                ax.vlines([low, high], y - .069, y + .069, color=color, lw=1.05)
            ax.plot(mid, y, marker=marker, ms=5.6, mec='white', mew=.55,
                    color=color, zorder=3)
            ax.text(col, 6 - i, format(values[1] * factor, fmt), va='center',
                    ha='center', color=INK, fontsize=8.35)
    ax.text(1.25, -1.2, 'Relative to the 50% median', ha='center',
            va='center', color=INK, fontsize=8.5)
    export(fig, 'figure4_stages')


def plot_annual_grid():
    # A fixed positive intensity scales all electricity quantiles by the same factor.
    grid = {r['ba']: float(r['direct_kg_co2_per_kwh']) for r in read('grid/site_factors.csv')}
    rates = (0, 50, 100)
    energy = [quantiles(f'H100 active {q}%', 'facility_kwh') for q in rates]
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list(
        'annual_co2', [(0, '#F1F8F8'), (.26, '#A8DCD4'), (.46, '#6EBCB2'),
                      (.62, '#117478'), (1, '#0C3454')])
    norm = matplotlib.colors.Normalize(0, 2.5)
    fig, ax = plt.subplots(figsize=(389 / 72, 192 / 72))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(-1.05, 3), ylim=(-.68, 3.83))
    ax.axis('off')
    ax.text(-1.02, 3.55, 'Grid region', va='center', color=INK, weight='bold', fontsize=9)
    ax.text(-1.02, 3.23, 'CO₂ intensity', va='center', color=MUTED, fontsize=8.5)
    for j, (q, kwh) in enumerate(zip(rates, energy)):
        ax.text(j + .5, 3.55, f'{q}% active', ha='center', va='center',
                color=INK, weight='bold', fontsize=9)
        ax.text(j + .5, 3.23, f'{kwh[1]:,.0f} kWh', ha='center', va='center',
                color=MUTED, fontsize=8.5)
    for i, ba in enumerate(('BPAT', 'PJM', 'MISO')):
        y = 2.5 - i
        ax.text(-1.02, y + .13, ba, color=INK, weight='bold', fontsize=9, va='center')
        ax.text(-1.02, y - .17, f'{grid[ba] * 1000:.1f} g CO₂/kWh',
                color=MUTED, fontsize=8.1, va='center')
        for j, kwh in enumerate(energy):
            low, mid, high = kwh * grid[ba] / 1000  # kg CO₂ to tonnes
            fill = ramp(norm(mid))
            color = 'white' if mid >= 1.5 else '#092C3C'
            ax.add_patch(plt.Rectangle((j + .012, y - .477), .976, .954, fc=fill, ec='none'))
            ax.text(j + .5, y + .135, f'{mid:.2f}', ha='center', va='center',
                    color=color, weight='bold', fontsize=11.5)
            ax.text(j + .5, y - .19, f'{low:.2f}–{high:.2f}', ha='center',
                    va='center', color=color, fontsize=8.5)
    ax.text(-1.02, -.29, 'Annual direct emissions (t CO₂)', va='center',
            weight='bold', color=INK, fontsize=8.5)
    scale = fig.add_axes([.493, .082, .48, .032])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm, ramp), cax=scale,
                 orientation='horizontal', ticks=np.arange(0, 2.6, .5))
    scale.tick_params(labelsize=8.35, colors=MUTED, length=2, pad=2)
    scale.set_frame_on(False)
    export(fig, 'figure5_grid')


plot_quarterly_stages()
plot_annual_grid()

cases=[]
for role in ('IC','Review-heavy'):
    for q in (30,50,70):
        c=f'{role} {q}%';ks=['attempts','api_hours','facility_kwh','kg_co2']
        nums=[metric(c,k) for k in ks]
        cases.append([role,str(q),f"{float(nums[0]['median']):.0f}",f"{60*float(nums[1]['median']):.1f}",f"{float(metric(c,'gpu_equiv_hours')['median']):.4f}",f"{1000*float(nums[2]['median']):.2f}",' / '.join(f"{1000*float(nums[3][k]):.2f}" for k in ('p10','median','p90'))])
rows('quarter.txt',cases)
rows('server.txt',[[f'{q}\\%',*[f"{float(metric(f'H100 active {q}%',k)['median']):,.0f}" for k in ('board_kwh','facility_kwh')], ' / '.join(f"{float(metric(f'H100 active {q}%','kg_co2')[v])/1000:.2f}" for v in ('p10','median','p90'))] for q in (0,50,100)])
counts=[]
for suite in ('Verified','Lancer'):
    a=[r for r in AGENTS if r['suite']==suite and r['status']=='complete']
    counts.extend([len(a),sum(int(r['accepted']) for r in a),sum(int(r['calls']) for r in a),f"{med(a,'seconds'):.1f}",f"{med(a,'input'):,.0f}",f"{med(a,'output'):,.0f}"])
keys=['N','Pass','Calls','Seconds','Input','Output']
pairs=list(zip([s+k for s in ('Verified','Lancer') for k in keys],counts))
pairs += [('GlobalKwh',f"{float(metric('IC 50%','facility_kwh')['mean'])*4*22e6/1e6:.2f}"),('GlobalTonnes',f"{float(metric('IC 50%','kg_co2')['mean'])*4*22e6/1000:.0f}")]
verified=[r for r in AGENTS if r['suite']=='Verified']
def stop_count(reason,gemini=False):
    return sum(r['outcome_reason']==reason and (not gemini or r['model'].startswith('gemini')) for r in verified)
pairs.extend([('PatchSubmitted',sum(r['outcome_reason'] in ('accepted','rejected','unappliable_patch','changes_grading_assets','empty_patch') for r in verified)),
              ('PatchReject',stop_count('rejected')),('FormatStops',stop_count('RepeatedFormatError')),
              ('BudgetStops',stop_count('LimitsExceeded')),('WallStops',stop_count('TimeExceeded')),
              ('GeminiFormat',stop_count('RepeatedFormatError',True)),('GeminiBudget',stop_count('LimitsExceeded',True)),
              ('GeminiWall',stop_count('TimeExceeded',True))])
sen='Review-heavy 50%';ic='IC 50%'
def fmt(case,measure,stat='median',factor=1,digits=2):
    return f"{float(metric(case,measure)[stat])*factor:,.{digits}f}"
pairs.extend([
    ('ReviewTasks',len({r['task'] for r in AGENTS if r['suite']=='Lancer'})),
    ('SenWh',fmt(sen,'facility_kwh',factor=1000)),('ICWh',fmt(ic,'facility_kwh',factor=1000)),
    ('SenG',fmt(sen,'kg_co2',factor=1000)),('SenLo',fmt(sen,'kg_co2','p10',1000)),('SenHi',fmt(sen,'kg_co2','p90',1000)),
    ('ICG',fmt(ic,'kg_co2',factor=1000)),('SenMinutes',fmt(sen,'api_hours',factor=60,digits=1)),
    ('SenInput',fmt(sen,'input_tokens',digits=0)),('SenOutput',fmt(sen,'output_tokens',digits=0)),
    ('SenAccept',fmt(sen,'accepted',digits=0))])
(TAB/'numbers.txt').write_text(''.join('\\newcommand{\\'+k+'}{'+str(v)+'}\n' for k,v in pairs))
