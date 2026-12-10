import { useMemo, useState, type ReactNode } from 'react';
import { ArrowDownUp, ArrowRight, ChevronsUpDown, Clock3, Database, ExternalLink, ListChecks, ShieldCheck, Zap } from 'lucide-react';
import { allocate, count, fmt, human, mean, MODEL, POLICY, SIM, V2_BUDGETS, V2_POLICIES, type Budget, type Cell, type Filters, type Snapshot, type Stage, type Version } from './data';
import { Empty } from './charts';

export const REPO = 'https://github.com/ZeyadAli999/deep-learning-research-2026/blob/2c05159d33b3ab3e145774f029dff78375c5b394/';
export function Card({ title, detail, extra, children, className = '' }:
  {title: string; detail?: string; extra?: ReactNode; children: ReactNode; className?: string}) {
  return <section className={'card ' + className}><div className="card-head"><div><h2>{title}</h2>{detail && <p>{detail}</p>}</div>{extra}</div>{children}</section>;
}
export function Tag({ children, tone = 'neutral' }: {children: ReactNode; tone?: string}) {
  return <span className={'tag ' + tone}>{children}</span>;
}
export function Legend({ items }: {items: [string, string][]}) {
  return <div className="legend">{items.map(([text, style]) => <span key={text}><i className={style}/>{text}</span>)}</div>;
}

export function Timeline({ stages, version, scored, onSelect }: {stages: Stage[]; version: Version; scored: boolean; onSelect: (r: Stage) => void}) {
  return <div className="timeline-scroll"><table className="timeline">
    <thead><tr><th>Checkpoint</th><th>Frozen</th><th>Execution</th><th>Shards</th><th>Steward</th></tr></thead>
    <tbody>{stages.map(row => {
      const verified = row.status === 'verified';
      const queued = row.status === 'queued';
      const stages = [
        {name: 'Pinned', color: 'blue'},
        {name: verified ? 'Complete' : queued ? 'Queued' : 'Unreported', color: verified ? 'teal' : queued ? 'amber' : ''},
        {name: verified ? (version === 'V1' ? '8 / 8 seals' : '75 / 75 seals') : 'Pending', color: verified ? 'teal' : ''},
        {name: scored ? 'Scored' : 'Locked', color: scored ? 'violet' : ''},
      ];
      return <tr key={row.model+row.seed}><th><button onClick={() => onSelect(row)} className="model-link">
        <span className={'model-icon ' + (row.model === 'resnet20' ? 'blue' : 'violet')}>{row.model === 'resnet20' ? 'R' : 'M'}</span>
        <span><b>{MODEL[row.model]}</b><small>Seed {row.seed}</small></span><ArrowRight size={13}/>
      </button></th>{stages.map((phase, index) => <td key={index}><span className={'phase ' + phase.color}><i/>{phase.name}</span></td>)}</tr>;
    })}</tbody>
  </table></div>;
}

export function Heatmap({ snapshot, cells, version, family, budget }: {snapshot: Snapshot; cells: Cell[]; version: Version; family: Filters['family']; budget: Budget}) {
  const [policy, setPolicy] = useState(version === 'V1' ? (budget === 3 ? 'entropy_rank' : budget === 5 ? 'fixed_five' : 'identity') : (budget === 1 || budget === 5 ? 'fixed' : 'benefit'));
  const [focus, setFocus] = useState('');
  const methods = version === 'V1' ? ({1:['identity'],3:['fixed_three','entropy_rank','random_expected'],5:['fixed_five']}[budget as 1|3|5])
    : budget === 1 || budget === 5 ? ['fixed'] : budget === 3 ? V2_POLICIES : V2_POLICIES.slice(0,6);
  const families = Object.entries(snapshot.families).filter(([key]) => family === 'all' || key === family);
  const filtered = cells.filter(r => r.policy === policy);
  const typeOrder = families.flatMap(([group, values]) => values.map((type, i) => ({ group, type, first: !i })));
  const rows = version === 'V1' ? typeOrder.filter(({type}) => snapshot.v1.cells.some(row => row.corruption === type)) : typeOrder;
  const selected = filtered.filter(r => r.corruption + '-' + r.severity === focus);
  const n = mean(selected.map(r => r.accuracy));
  return <><div className="panel-toolbar"><label>Policy <select value={policy} onChange={e => {setPolicy(e.target.value); setFocus('');}}>
    {methods.map(k => <option key={k} value={k}>{POLICY[k]}</option>)}</select></label>
    <span className="muted">{version === 'V1' ? 'V1 tested severities 2 and 4' : '15 registered types · 5 severities'}</span></div>
    <div className="heat-scroll"><table className="heat"><thead><tr><th>Corruption type</th>{V2_BUDGETS.map(s=><th key={s}>{s}</th>)}</tr></thead><tbody>
      {rows.map(({group,type,first}) => <tr key={type} className={first ? 'family-start' : ''}><th>{human(type)}<span>{group}</span></th>
        {V2_BUDGETS.map(severity => {
          const value = mean(filtered.filter(r => r.corruption === type && r.severity === severity).map(r => r.accuracy));
          const key = type+'-'+severity;
          return <td key={severity}><button title={human(type)+ ' severity '+ severity + (value === null ? ' · no scored value' : ' · '+fmt(value,2)+'%')}
            aria-label={human(type)+' severity '+severity+(value === null ? ' · unavailable' : ' · '+fmt(value,1)+'% accuracy')} aria-pressed={focus===key} className={value===null ? 'no-value' : ''}
            style={value === null ? undefined : {backgroundColor: 'rgba(19, 127, 115, '+Math.max(0.10, (value-43)/75)+')'}}
            disabled={value === null} onClick={() => setFocus(key)}>{value === null ? '–' : fmt(value,1)}</button></td>;
        })}</tr>)}
    </tbody></table></div>
    {focus && <div className="drill" role="status"><b>{human(focus.replace('-', ' · severity '))}</b>
      <span>{n === null ? 'No scored value in the selected scope.' : fmt(n,3)+'% accuracy · '+selected.length+' aggregate cells'}</span></div>}
    {!focus && <p className="footnote"><Database size={14}/> Click a severity cell for the active scope and denominator.</p>}
  </>;
}

type SummaryRow = ReturnType<typeof import('./data').policySummary>[number];
export function Policies({ rows, version, onPolicy }: {rows: SummaryRow[]; version: Version; onPolicy?: (key: string) => void}) {
  const [sort, setSort] = useState<{key: 'policy'|'accuracy'|'passes'|'helpful'|'harmful'|'deviation'; desc: boolean}>({key:'accuracy',desc:true});
  const fields = [['policy','Policy'],['accuracy','Accuracy'],['passes','Passes'],['helpful','Helpful'],['harmful','Harmful'],['deviation','Drift']] as const;
  const ordered = useMemo(() => [...rows].sort((a,b) => {
    const key = sort.key;
    const difference = key === 'policy' ? (POLICY[a.policy] || a.policy).localeCompare(POLICY[b.policy] || b.policy) : a[key]-b[key];
    return sort.desc ? -difference : difference;
  }), [rows,sort]);
  if (!rows.length) return <Empty title="No scores match the filters"
    text={version === 'V2' ? 'Registered policies and budget levels are available in the protocol and demo.' : 'Change model, family, or logical budget to see V1 rows.'}/>;
  return <div className="table-scroll"><table className="scores"><thead><tr>{fields.map(([key,label]) =>
    <th key={key} aria-sort={sort.key===key ? (sort.desc?'descending':'ascending') : 'none'}><button onClick={() =>
      setSort(prev => ({key,desc:prev.key===key ? !prev.desc : key!=='policy'}))}>{label}<ArrowDownUp size={11}/></button></th>)}</tr></thead>
    <tbody>{ordered.map(row => <tr key={row.model+row.passes+row.policy}><th>{onPolicy ? <button className="plain-link" onClick={() => onPolicy(row.policy)}>{POLICY[row.policy] || row.policy}</button> : POLICY[row.policy] || row.policy}</th>
      <td>{fmt(row.accuracy,3)}%</td><td>{fmt(row.passes)}</td><td>{fmt(row.helpful)}%</td><td>{fmt(row.harmful)}%</td><td>{fmt(row.deviation)}</td></tr>)}</tbody>
  </table></div>;
}

export function PolicyDrill({ cells, policy }: {cells: Cell[]; policy: string}) {
  const selected = cells.filter(row=>row.policy===policy);
  const seeds = [...new Set(selected.map(row=>row.seed))];
  return <div className="drill"><b>{POLICY[policy] || policy}</b><span>
    {seeds.map(seed => 'Seed '+seed+' · '+fmt(mean(selected.filter(r=>r.seed===seed).map(r=>r.accuracy))!,3)+'%').join('   /   ')}
  </span><small>{selected.length} aggregate cells in this filter. Helpful and harmful rates use all evaluated images.</small></div>;
}

export function Demo({ initial }: {initial: Budget}) {
  const [budget, setBudget] = useState<Budget>(initial);
  const [sort, setSort] = useState<'id'|'entropy'|'benefit'>('id');
  const entropy = allocate(SIM,budget,'entropy');
  const benefit = allocate(SIM,budget,'benefit');
  const rows = [...SIM].sort((a,b) =>
    sort==='id' ? a.id.localeCompare(b.id) : sort==='entropy' ? b.entropy-a.entropy : (b.help-b.harm)-(a.help-a.harm));
  return <Card title="Exact-budget allocation" detail="The same 12 synthetic examples pass through both ranking policies." extra={<Tag tone="violet">Synthetic demo</Tag>}>
    <div className="demo-top"><div className="segmented" aria-label="Demo passes per image">{V2_BUDGETS.map(b =>
      <button aria-pressed={budget===b} key={b} onClick={()=>setBudget(b)}>{b}×</button>)}</div>
      <span><b>{120*budget} logical passes</b> · {30*(budget-1)} of 120 images upgraded</span></div>
    <p className="method-caption">Each image starts with identity. An upgrade adds a horizontal flip and three two-pixel shifts. Entropy ranks uncertainty. Signed benefit estimates P(help) minus P(harm) from identity-view entropy, maximum probability, the top-two margin, and predicted class. An upgrade helps when it corrects an error and harms when it introduces one. The 12 examples below illustrate how the same quota can go to different images.</p>
    <div className="demo-grid"><div><b><i className="blue"/>Entropy rank</b><div>{SIM.map(row=><span title={'Image '+row.id+(entropy.selected.has(row.id)?' expanded':' identity only')} key={row.id} className={entropy.selected.has(row.id)?'blue':''}>{row.id}</span>)}</div></div>
      <div><b><i className="teal"/>Signed benefit</b><div>{SIM.map(row=><span title={'Image '+row.id+(benefit.selected.has(row.id)?' expanded':' identity only')} key={row.id} className={benefit.selected.has(row.id)?'teal':''}>{row.id}</span>)}</div></div></div>
    <div className="table-scroll"><table className="scores"><thead><tr>
      <th><button onClick={()=>setSort('id')}>Image<ChevronsUpDown size={12}/></button></th>
      <th><button onClick={()=>setSort('entropy')}>Entropy<ChevronsUpDown size={12}/></button></th>
      <th><button onClick={()=>setSort('benefit')}>P(help) − P(harm)<ChevronsUpDown size={12}/></button></th><th>Entropy passes</th><th>Benefit passes</th>
    </tr></thead><tbody>{rows.map(row=><tr key={row.id}><th>{row.id}</th><td>{fmt(row.entropy)}</td><td>{fmt(row.help-row.harm)}</td><td>{entropy.selected.has(row.id)?5:1}</td><td>{benefit.selected.has(row.id)?5:1}</td></tr>)}</tbody></table></div>
    <p className="footnote"><Zap size={14}/> Each example costs one identity pass. Expanding one example adds four views under either policy.</p>
  </Card>;
}

export function V2Diagnostics({ result, models }: {result: NonNullable<Snapshot['v2']>; models: (keyof typeof MODEL)[]}) {
  return <Card title="Calibration and oracle headroom" detail="45 new-type conditions · all three seeds per backbone">
    {models.map(model=>{
      const {events,bins,budgets}=result.diagnostics[model];
      return <section className="scope-section" key={model}>
        <h3>{MODEL[model]}</h3>
        <p className="footnote">Full five-view upgrade. {events.map(row=>
          human(row.event)+' prevalence '+fmt(100*row.prevalence,2)+'% · Brier '+fmt(row.brier,5)).join(' / ')}</p>
        <details className="primary-scope"><summary>Reliability bins</summary>
          <div className="timeline-scroll" tabIndex={0} role="region" aria-label={MODEL[model]+' reliability bins'}><table className="timeline">
            <thead><tr><th scope="col">Bin range</th><th scope="col">Count</th><th scope="col">Mean predicted benefit</th><th scope="col">Mean observed benefit</th></tr></thead>
            <tbody>{bins.map(row=><tr key={row.bin}><th scope="row">{fmt(-1+row.bin/5,1)} to {fmt(-1+(row.bin+1)/5,1)}</th>
              <td>{count(row.count)}</td><td>{row.prediction===null?'—':fmt(row.prediction,5)}</td><td>{row.outcome===null?'—':fmt(row.outcome,5)}</td></tr>)}</tbody>
          </table></div>
        </details>
        <div className="timeline-scroll" tabIndex={0} role="region" aria-label={MODEL[model]+' oracle headroom'}><table className="timeline">
          <thead><tr><th scope="col">Passes/image</th><th scope="col">Policy accuracy (%)</th><th scope="col">Oracle accuracy (%)</th><th scope="col">Headroom (pp)</th></tr></thead>
          <tbody>{budgets.map(row=><tr key={row.budget}><th scope="row">{row.budget}</th>
            <td>{fmt(row.actual,4)}</td><td>{fmt(row.oracle,4)}</td><td>{fmt(row.headroom,4)}</td></tr>)}</tbody>
        </table></div>
      </section>;
    })}
    <p className="footnote">The oracle allocates the same quota using scored outcomes. The policy uses signed benefit at budgets 2–4 and the shared endpoints at 1 and 5.</p>
  </Card>;
}

export function Runtime({ snapshot }: {snapshot: Snapshot}) {
  if (snapshot.v2) {
    const reviewed = snapshot.v2;
    return <Card title="Completed V2 execution" detail="Reviewed Task 15 aggregate evidence · all six frozen checkpoints" extra={<Tag tone="teal">Scorer complete</Tag>}>
      <div className="runtime-grid">
        <div><ShieldCheck size={18}/><b>{count(reviewed.verifiedShards)}</b><span>Verified condition shards</span></div>
        <div><Database size={18}/><b>{fmt(snapshot.v2ActualForwards/1e6,1)}M</b><span>Actual cached image-view forwards</span></div>
        <div><Zap size={18}/><b>{snapshot.gpuMinutes === null ? '—' : fmt(snapshot.gpuMinutes,1) + ' min'}</b><span>Combined GPU account meter</span></div>
      </div>
      <div className="timeline-scroll" tabIndex={0} role="region" aria-label="Six checkpoint execution receipts"><table className="timeline">
        <thead><tr><th scope="col">Backbone and seed</th><th scope="col">Shards</th><th scope="col">Image-view forwards</th><th scope="col">Worker time</th></tr></thead>
        <tbody>{reviewed.segments.map((row,i)=><tr key={row.model+row.seed+'-'+i}>
          <th scope="row">{MODEL[row.model]} · {row.seed}</th><td>{count(row.shards)}</td><td>{count(row.forwards)}</td><td>{fmt(row.seconds,1)} s</td>
        </tr>)}</tbody>
      </table></div>
      <p className="footnote">The cache is computed once per condition. Logical allocation costs count the views a policy calls for. The GPU meter also includes the steward stages.</p>
      <a className="plain-link inline-link" href="https://github.com/ZeyadAli999/deep-learning-research-2026/blob/2c05159d33b3ab3e145774f029dff78375c5b394/docs/v2/evidence/task15/results/authenticated-score-execution.json" target="_blank" rel="noreferrer">Open authenticated scoring evidence <ExternalLink size={13}/></a>
    </Card>;
  }
  if (!snapshot.runtime) return <Empty title="Execution evidence unavailable" text="Generate the reviewed aggregate snapshot." />;
  return <Card title="Archived seed-17 execution" detail={'Kaggle verification receipt · ResNet-20 seed 17 · '+new Date(snapshot.runtime.date).toLocaleString('en-GB',{timeZone:'Africa/Cairo'})+' Cairo'} extra={<Tag tone="teal">Verified receipt</Tag>}>
    <div className="runtime-grid"><div><Clock3 size={18}/><b>{fmt(snapshot.runtime.seconds,1)} s</b><span>Worker wall time</span></div>
      <div><Database size={18}/><b>{count(snapshot.runtime.peakMiB)} MiB</b><span>Peak reserved VRAM</span></div>
      <div><Zap size={18}/><b>{snapshot.runtime.gpu}</b><span>Accelerator</span></div></div>
    <dl className="runtime-accounting"><div><dt>Submission to first observed running state</dt><dd>{fmt(snapshot.runtime.queueSeconds/3600,2)} h</dd></div>
      <div><dt>Task 15 account-meter delta at the receipt</dt><dd>9.6 GPU min</dd></div>
      <div><dt>Actual shared-cache image-view forwards</dt><dd>2,700,000</dd></div></dl>
    <p className="footnote">An online policy latency or energy benchmark is unavailable. Logical passes count views an allocation would use.</p>
    <a className="plain-link inline-link" href={REPO+'docs/v2/evidence/task15/resnet20-17-verified.json'} target="_blank" rel="noreferrer">Open verification receipt <ExternalLink size={13}/></a>
  </Card>;
}
export function Reports({ snapshot }: {snapshot: Snapshot}) {
  const sources = [
    ['V1 aggregate results', 'paper/results/task07/analysis.json', 'Scored V1 evaluation'],
    ['V2 locked protocol', 'docs/v2/PROTOCOL.md', 'Prespecified policies, budgets and comparisons'],
    ['V2 analysis registration', 'docs/v2/STATISTICAL_ANALYSIS.md', 'Primary effects and uncertainty procedure'],
    ['V2 execution evidence', 'docs/v2/LOCKED_EVALUATION.md', 'Runtime and seal requirements'],
    ...(snapshot.v2 ? [['V2 reviewed results', 'docs/v2/evidence/task15/results/RESULTS.md', 'Registered effects, figures and reconciled execution']] : []),
    ['V1 course release', 'paper/RELEASE.md', 'Manuscript and reproduction commands'],
  ];
  return <Card title="Reports and reproducibility" detail="Trace every dashboard view to the versioned research artifacts.">
    <div className="report-list">{sources.map(([name,url,detail])=><a key={name} href={REPO+url} target="_blank" rel="noreferrer">
      <ListChecks size={18}/><span><b>{name}</b><small>{detail}</small></span><ExternalLink size={14}/></a>)}</div>
    <div className="drill"><ShieldCheck size={16}/><div><b>Frozen V2 lock</b><code>{snapshot.lock}</code></div></div>
  </Card>;
}
