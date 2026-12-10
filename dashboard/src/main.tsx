import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, ArrowDownToLine, ArrowRight, BarChart3, BookOpenText, ChartNoAxesCombined, Check, ChevronDown, CircleHelp, Clock3, Cpu, FlaskConical, Gauge as GaugeIcon, Layers3, LayoutDashboard, ListChecks, LockKeyhole, Menu, Network, Radar, ShieldCheck, SlidersHorizontal, Sparkles, Timer, X, Zap } from 'lucide-react';
import '@fontsource-variable/inter';
import './styles.css';
import { Curve, Empty, Forest, Gate, Gauge } from './charts';
import { Card, Demo, Heatmap, Legend, Policies, PolicyDrill, Reports, Runtime, Tag, V2Diagnostics } from './panels';
import { count, coverage, csv, DEFAULT, fmt, human, mean, MODEL, policySummary, selectCells, signed, snapshot, transferSummary, V2_BUDGETS, POLICY, type Budget, type Filters, type Seed, type Snapshot, type Stage, type Version } from './data';
import { Timeline } from './panels';

const NAV = [
  ['Research Overview', LayoutDashboard], ['Experiments', FlaskConical], ['Model Comparison', Layers3],
  ['Compute Budgets', GaugeIcon], ['Corruption Analysis', Radar], ['Statistical Analysis', ChartNoAxesCombined],
  ['Ablation Studies', SlidersHorizontal], ['Interactive Demo', Sparkles], ['Execution Evidence', Timer],
  ['Reports & Reproducibility', BookOpenText],
] as const;
type View = typeof NAV[number][0];
type Category = 'All'|'Experiments'|'Checkpoints'|'Verification'|'Results';
const CATEGORIES: Category[] = ['All','Experiments','Checkpoints','Verification','Results'];
const v1Stages: Stage[] = [17,41,83].map(seed => ({model:'resnet20',seed:seed as Seed,status:'verified'}));
const captions: Record<View,string> = {
  'Research Overview':'Compute-matched test-time augmentation under image corruption.',
  Experiments:'Follow frozen checkpoints from Kaggle submission to independent seal verification.',
  'Model Comparison':'Compare scored policy outcomes within the selected study and scope.',
  'Compute Budgets':'Trace logical allocation costs separately from measured computation.',
  'Corruption Analysis':'Explore accuracy by corruption type and severity.',
  'Statistical Analysis':'Inspect prespecified paired effects and confidence intervals.',
  'Ablation Studies':'Inspect attribution comparisons within the registered budget.',
  'Interactive Demo':'See how entropy and signed benefit allocate the same exact budget.',
  'Execution Evidence':'Inspect worker time, queue observations, and shared-cache computation.',
  'Reports & Reproducibility':'Open the study protocol, aggregates and reproducibility evidence.',
};
type Event = {category: Exclude<Category,'All'>; title: string; text: string; stamp: string; target: View};
const cairoStamp = (value: string) =>
  new Date(value).toLocaleString('en-GB',{timeZone:'Africa/Cairo',dateStyle:'medium',timeStyle:'short'}) + ' Cairo';
function events(data: Snapshot, v: Version): Event[] {
  const released: Event = {category:'Results',title:'V1 results verified',text:'Scored aggregates and adjusted intervals are available for the course release.',stamp:'Dec 5 · Task 07',target:'Statistical Analysis'};
  if (v==='V1') return [released,{category:'Verification',title:'24 prediction seals verified',text:'The steward verified all seed-condition outputs before scoring.',stamp:'Dec 5 · Task 07',target:'Experiments'}];
  return [
    ...(data.v2 ? [
      {category:'Results',title:'V2 locked results available',text:'Signed benefit trailed entropy on both backbones on the registered new types.',stamp:cairoStamp(data.snapshot),target:'Statistical Analysis'} as const,
      {category:'Verification',title:'All 450 shards verified',text:'The scored release binds all six checkpoint caches and the completed steward run.',stamp:'Task 15 · complete',target:'Execution Evidence'} as const,
    ] : [{category:'Verification',title:'ResNet-20 seed 17 verified',text:'ResNet-20 seed 17 matched the frozen runtime and shard lock.',stamp:'Dec 7 · 13:32 Cairo',target:'Experiments'} as const]),
    {category:'Checkpoints',title:'Six checkpoints frozen',text:'Three seeds per backbone and all 12 fitted predictors are bound to the lock.',stamp:'Task 15 · Phase A',target:'Model Comparison'},
    {category:'Verification',title:'Steward environment qualified',text:'Independent Linux replay matched the registered numerical digest.',stamp:'Task 15 · Phase A',target:'Reports & Reproducibility'},
  ];
}

function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const anchor = Object.assign(document.createElement('a'),{href:url,download:name});
  anchor.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

function Console({ data }: {data: Snapshot}) {
  const [version, setVersion] = useState<Version>('V2');
  const [view, setView] = useState<View>('Research Overview');
  const [filter, setFilter] = useState<Filters>(DEFAULT);
  const [category, setCategory] = useState<Category>('All');
  const [adjusted, setAdjusted] = useState(true);
  const [policy, setPolicy] = useState('');
  const [exportOpen, setExportOpen] = useState(false);
  const [mobileOpen,setMobileOpen] = useState(false);
  const [notice,setNotice] = useState('');
  const [showFilters,setShowFilters] = useState(false);
  const result = version === 'V1' ? data.v1 : data.v2;
  const pending = version === 'V2' && !data.v2;
  const cells = useMemo(()=>selectCells(data,version,filter),[data,version,filter]);
  const summaries = useMemo(()=>policySummary(cells),[cells]);
  const curveCells = useMemo(()=>selectCells(data,version,filter,true),[data,version,filter]);
  const models = (Object.keys(MODEL) as (keyof typeof MODEL)[]).filter(m =>
    (version === 'V2' || m === 'resnet20') && (filter.model === 'all' || filter.model === m));
  const scope = (model: keyof typeof MODEL) => MODEL[model] + ' · ' + (filter.seed==='all'?'3 seeds':'seed '+filter.seed) + ' · ' + (filter.family==='all'?'all evaluated corruptions':filter.family);
  const receiptTime = cairoStamp(data.snapshot);
  const v2Coverage = coverage(data,filter);
  const all = version === 'V1' ? selectCells(data,'V1',filter,true) : [];
  const v1Items = all.filter(row => row.policy === 'identity').map(r => ({model:r.model, seed:r.seed, severity:r.severity,type:r.corruption,status:'verified' as const}));
  const items = version === 'V1' ? v1Items : v2Coverage.items;
  const verified = version==='V1' ? items.length : v2Coverage.verified;
  const stages = version==='V1' ? v1Stages.filter(r => (filter.model==='all'||r.model===filter.model)&&(filter.seed==='all'||r.seed===filter.seed)) : v2Coverage.stages;
  const actual = version==='V1' ? data.v1ActualForwards : data.v2ActualForwards;
  const planned = version==='V1' ? 288000 : 16200000;
  const datasetEffects = (result?.effects || []).filter(e=>filter.model === 'all' || filter.model === e.model);
  const activity = events(data,version).filter(e => category==='All'||category===e.category);
  const changeTab = (name: View) => {
    setView(name);setMobileOpen(false);setPolicy('');
    window.scrollTo({top:0,behavior:'instant'});
  };
  const changeVersion = (next: Version) => {
    setVersion(next);setFilter(DEFAULT);setCategory('All');setPolicy('');
  };
  const changeFilter = <K extends keyof Filters>(key: K, value: Filters[K]) => {setFilter(prev=>({...prev,[key]:value}));setPolicy('');};
  const onCheckpoint = (r: Stage) => {setFilter(prev=>({...prev,model:r.model,seed:r.seed}));changeTab('Experiments');};

  const exportReport = (kind: 'csv'|'json') => {
    setExportOpen(false);
    if(kind==='csv' && !cells.length) {setNotice('No scored policy rows are available for the selected scope.');return;}
    const filename = 'shiftlab-'+version.toLowerCase()+(kind==='csv'?'-policies.csv':'-report.json');
    if(kind==='csv') download(filename,csv(summaries.map(row=>({study:version, seed:filter.seed, budget:row.passes, family:filter.family, ...row}))),'text/csv;charset=utf-8');
    else download(filename,JSON.stringify({study:version,asOf:data.snapshot,filters:filter,lockedResults:pending?'pending':'available',
      verifiedShards:verified,shardsInScope:items.length,globalActualForwards:actual,globalPlannedForwards:planned,
      cells,effects:datasetEffects, effectScope:'Registered estimands across all prespecified seeds and conditions',
      source:version==='V1'?'paper/results/task07':'Task 15 reviewed steward aggregates',
      reviewedManifestSha256:version==='V2'?data.v2?.manifestSha:undefined},null,2),'application/json');
    setNotice(filename+' downloaded.');
  };

  function policyPanel(title = 'Model and policy comparisons', rows = summaries) {
    return <Card title={title} detail="Top-1 accuracy and flips relative to identity." extra={<Tag tone={pending?'amber':'teal'}>{pending?'Awaiting scoring':version+' scored'}</Tag>}>
      {models.map(model => <section className="scope-section" key={model}>
        <h3>{scope(model)} · {filter.budget} passes/image</h3>
        <Policies rows={rows.filter(row=>row.model===model)} version={version} onPolicy={p=>setPolicy(model+'/'+p)}/>
        {policy.startsWith(model+'/') && <PolicyDrill cells={cells.filter(row=>row.model===model)} policy={policy.split('/')[1]}/>}
      </section>)}
    </Card>;
  }
  const compareControl = <div className="segmented"><button aria-pressed={adjusted} onClick={()=>setAdjusted(true)}>97.5%</button><button aria-pressed={!adjusted} onClick={()=>setAdjusted(false)}>95%</button></div>;
  const forestPanel = <Card title="Paired effects" detail={version==='V2'?'Signed benefit − entropy rank · three passes per image · 45 new-type conditions · three seeds per backbone':'Archival V1 estimands · all eight conditions and three seeds · independent of exploration filters'} extra={compareControl}>{pending && models.map(model=><div className="pending-row" key={model}><b>{MODEL[model]}</b><span>Primary effect pending</span></div>)}
    <Forest effects={datasetEffects} adjusted={adjusted}/>
    {version==='V2' && <details className="primary-scope"><summary>Registered primary conditions</summary>
      <p>Impulse noise, glass blur, zoom blur, snow, frost, fog, brightness, contrast, and elastic transform at severities 1–5. The two architecture effects are separate hypotheses. Seed labels identify training runs within each backbone.</p>
    </details>}</Card>;
  const transfer = version==='V2' && data.v2 && <Card title="Transfer across corruption types"
    detail="Signed benefit minus entropy (pp) at three passes/image · all three seeds · complete corruption groups">
    <div className="timeline-scroll" tabIndex={0} role="region" aria-label="Transfer contrasts"><table className="timeline"><thead><tr>
      <th scope="col">Backbone</th><th scope="col">Source noise (10)</th><th scope="col">New types (45)</th><th scope="col">V1 types (20)</th>
    </tr></thead><tbody>{models.map(model=>{
      const row=transferSummary(data.v2!.cells,model);
      return <tr key={model}><th scope="row">{MODEL[model]}</th>
        {[row.source,row.newTypes,row.familiar].map((value,i)=><td key={i}>{value===null?'—':signed(value,4)}</td>)}</tr>;
    })}</tbody></table></div>
    <p className="footnote">The new-type column matches the primary scope. Source-noise and V1-type effects are descriptive.</p>
  </Card>;
  const timeline = <Card title="Experiment timeline" detail={version==='V2'?'Recorded evidence · '+receiptTime:'V1 locked scoring and provenance'} extra={<Tag tone="teal">Static snapshot</Tag>} className="timeline-card">
    {stages.length ? <Timeline stages={stages} version={version} scored={!!result} onSelect={onCheckpoint}/> : <Empty title="No checkpoints match" text="Select a model evaluated in this study."/>}
  </Card>;
  const heat = <Card title="Corruption severity heatmap" detail="Top-1 accuracy (%) at the selected budget." extra={<Tag tone={pending?'amber':'teal'}>{pending?'Awaiting scores':version+' scored'}</Tag>}>
    {pending ? <Empty title="Corruption scores pending" text="The heatmap opens after the reviewed steward release." locked/> :
      models.map(model=><section className="scope-section" key={model}><h3>{scope(model)} · {filter.budget} passes/image</h3>
        <Heatmap key={version+model+filter.budget+filter.family} snapshot={data} cells={cells.filter(r=>r.model===model)} version={version} family={filter.family} budget={filter.budget}/>
      </section>)}
  </Card>;
  const budgets = <Card title="Accuracy vs. compute budget" detail="Each point averages its own matched budget. V2 endpoints share one fixed-view result." extra={<Tag tone="blue">{pending?'Awaiting scores':version+' scored'}</Tag>}>
    {pending ? <Empty title="V2 budget curves pending" text="The locked evaluation compares budgets one through five on each backbone." locked/> :
      models.map(model=><section className="scope-section" key={model}><h3>{scope(model)} · all registered curve budgets</h3>
        <Curve key={version+model} cells={curveCells.filter(r=>r.model===model)} scope={version}/>
      </section>)}
  </Card>;
  const threshold = <Card title="V1 threshold transfer" detail="Archival reference · ResNet-20 · 3 seeds · all eight V1 conditions · variable realized budget">
    <p className="method-caption">A cutoff calibrated on noise reduced mean absolute drift across the registered conditions. It still underspent and worsened absolute drift on defocus blur and pixelation at severity 2.</p>
    <div className="threshold-grid">{['clean_cutoff','noise_cutoff'].map(p=>{
      const rows=data.v1.cells.filter(r=>r.policy===p);
      return <div key={p}><b>{POLICY[p]}</b><span>{fmt(mean(rows.map(r=>r.passes))!,3)} passes/image</span>
        <small>Signed drift {signed(mean(rows.map(r=>r.deviation))!,3)} · absolute drift {fmt(mean(rows.map(r=>Math.abs(r.deviation)))!,3)} passes/image</small></div>;
    })}</div>
  </Card>;
  const narrative = <section className="research-intro">
    <div className="study-kicker">CIFAR-10-C · Selective test-time augmentation</div>
    <h2>From Uncertainty to Predicted Benefit</h2>
    <p className="research-subtitle">Budgeted test-time augmentation under corruption shift</p>
    <div className="study-path">
      <button onClick={()=>{changeVersion('V1');changeTab('Model Comparison');}}><span>V1 · Accepted evidence</span><b>Where uncertainty helps</b><small>Entropy beat expected random at equal cost. Fixed-three was descriptively stronger.</small><ArrowRight size={16}/></button>
      <button onClick={()=>{changeVersion('V2');changeTab('Statistical Analysis');}}><span>V2 · {data.v2?'Reviewed results':'Locked evaluation'}</span><b>Does predicted benefit transfer?</b><small>{data.v2?'Signed benefit avoided harmful flips and lost more corrections on new types.':'Rank by predicted corrections minus predicted harms using identity-only features.'}</small><ArrowRight size={16}/></button>
    </div>
    <p className="synthesis">Both studies ration extra views. V2 fits its predictor on training-derived development data and evaluates 7,200 previously unused test IDs across 15 corruption types and five severities (75 conditions), with three seeds per backbone. Different test populations prevent interpreting raw V1 and V2 means as a controlled effect.</p>
  </section>;
  function metrics(): ReactNode {
    return <div className="metrics">
      <Card title="Evaluation coverage" extra={<Tag tone="teal">{version==='V1'?'Scored':'Sealed'}</Tag>} className="metric coverage-card" detail={version==='V2'?receiptTime:'Task 07 archival release'}>
        <div className="metric-label"><ShieldCheck size={15}/> Prediction shards</div>
        <div className="metric-value">{count(verified)}<span> / {count(items.length)} verified</span></div>
        <div className="shards" role="img" aria-label={count(verified)+' of '+count(items.length)+' verified shards'}>{items.map(row=>
          <span key={row.model+row.seed+row.type+row.severity} className={row.status} title={MODEL[row.model]+' · Seed '+row.seed+' · '+human(row.type)+' '+row.severity+' · '+row.status}/>)}</div>
        <Legend items={version==='V1'?[['Verified','teal']]:[['Verified','teal'],['Unreported','gray']]}/>
      </Card>
      <Card title="Scientific results" extra={<Tag tone={pending?'amber':'blue'}>{pending?'Pending':version+' scored'}</Tag>} className="metric">
        <div className="metric-label"><Activity size={15}/> Registered comparisons</div>
        {pending ? <div className="metric-pending">{models.map(model=><div className="pending-row" key={model}><b>{MODEL[model]}</b><span>Pending</span></div>)}</div> :
          datasetEffects.filter(e=>e.unit==='pp').map(e=><div className="metric-effect" key={e.model}>
            <b>{MODEL[e.model]}</b><span>{signed(e.estimate,3)} pp</span><small>97.5% CI [{e.adjusted.map(x=>fmt(x,3)).join(', ')}]</small></div>)}
        <p className="metric-note">{version==='V2'?'45 new-type conditions · matched three-pass budget':'V1 archival contrast · global registered scope'}</p>
      </Card>
      <Card title="Compute accounting" extra={<Tag tone="blue">Measured cache</Tag>} className="metric">
        <div className="metric-label"><Zap size={15}/> Actual image-view forwards</div>
        <div className="metric-value">{actual>=1e6?fmt(actual/1e6,2)+'M':count(actual)}<span> / {planned>=1e6?fmt(planned/1e6,1)+'M':count(planned)}</span></div>
        <div className="segments" aria-label="Registered checkpoint cache stages">{(version==='V1'?v1Stages:data.stages).map(r=>
          <span title={MODEL[r.model]+' seed '+r.seed+' · '+r.status} className={r.status} key={r.model+r.seed}/>)}</div>
        <dl className="stat-pair"><div><dt>Logical budgets</dt><dd>{version==='V2'?'1–5':'1, 3, 5 fixed'} passes/img</dd></div><div><dt>Account meter</dt><dd>{version==='V2'?(data.gpuMinutes!==null ? fmt(data.gpuMinutes,1)+' min recorded' : data.gpuUpperBound!==null ? '≤ '+fmt(data.gpuUpperBound,1)+' min' : 'Pending'):'2.4 min recorded'}</dd></div></dl>
      </Card>
    </div>;
  }

  return <div className="app-shell">
    <a className="skip" href="#workspace">Skip to research workspace</a>
    <header className="mobile-bar"><button className="icon-button" aria-label={mobileOpen?'Close navigation':'Open navigation'} onClick={()=>setMobileOpen(v=>!v)}>{mobileOpen?<X/>:<Menu/>}</button><b>ShiftLab</b><Tag tone="teal">{version} workspace</Tag></header>
    <aside className={'sidebar '+(mobileOpen?'mobile-open':'')} aria-label="Research navigation">
      <div className="brand"><span><Network size={21} strokeWidth={1.8}/></span><div><b>ShiftLab</b><small>Research Console</small></div></div>
      <label className="workspace-select"><span className="workspace-icon"><Layers3 size={16}/></span><span><small>Workspace</small><b>Robust Vision</b></span>
        <select aria-label="Workspace version" value={version} onChange={e=>changeVersion(e.target.value as Version)}><option value="V2">V2 study</option><option value="V1">V1 release</option></select><ChevronDown size={13}/></label>
      <div className="nav-label">Research workspace</div>
      <nav>{NAV.map(([name,Icon])=><button key={name} onClick={()=>changeTab(name)} aria-current={view===name?'page':undefined}>
        <Icon size={17}/><span>{name}</span>{name==='Experiments'&&<small>{version==='V2'?6:3}</small>}
        {name==='Corruption Analysis'&&<small>{version==='V2'?75:8}</small>}</button>)}</nav>
      <div className="side-footer"><div className="side-progress"><div><ShieldCheck size={16}/> <b>{version==='V2'?'Evaluation lock':'V1 course release'}</b></div>
        <span>{version==='V1'?'Verified and scored':data.v2?'Verification complete':'Scoring gate pending'}</span>
        <div className="progress-line"><span style={{width:(version==='V1'?100:coverage(data,DEFAULT).verified/450*100)+'%'}}/></div>
        <small>{version==='V1'?'24 / 24 verified shards':coverage(data,DEFAULT).verified+' / 450 verified shards'}</small></div>
        <button className="side-link" onClick={()=>changeTab('Reports & Reproducibility')}><BookOpenText size={15}/> Protocol & evidence <ArrowRight size={13}/></button></div>
    </aside>
    <main id="workspace" className="workspace">
      <header className="workspace-head"><div><p className="breadcrumb">Research workspace <span>/</span> {version} {version==='V2'?'evaluation':'release'}</p>
        <h1>{view}</h1><p>{captions[view]}</p></div>
        <div className="header-actions"><button className="soft-button" aria-expanded={showFilters} onClick={()=>setShowFilters(v=>!v)}><SlidersHorizontal size={15}/> Filters</button>
        <div className="export"><button className="primary-button" onClick={()=>setExportOpen(v=>!v)} aria-expanded={exportOpen}><ArrowDownToLine size={16}/> Export <ChevronDown size={13}/></button>
          {exportOpen&&<div className="export-menu" onKeyDown={e=>{if(e.key==='Escape')setExportOpen(false);}}>
            <button onClick={()=>exportReport('csv')}><BarChart3 size={15}/> Policy summary CSV</button><button onClick={()=>exportReport('json')}><ListChecks size={15}/> Scoped report JSON</button></div>}</div></div>
      </header>
      <div className={'filters '+(showFilters?'expanded':'')}>
        <div className="segmented study-toggle" aria-label="Study version"><button aria-pressed={version==='V2'} onClick={()=>changeVersion('V2')}>V2 locked</button><button aria-pressed={version==='V1'} onClick={()=>changeVersion('V1')}>V1 release</button></div>
        <label>Model <select aria-label="Model filter" value={filter.model} onChange={e=>changeFilter('model',e.target.value as Filters['model'])}>
          <option value="all">All models</option>{Object.entries(MODEL).filter(([key])=>version==='V2'||key==='resnet20').map(([key,name])=><option key={key} value={key}>{name}</option>)}</select></label>
        <label>Seed <select aria-label="Seed filter" value={filter.seed} onChange={e=>changeFilter('seed',e.target.value==='all'?'all':Number(e.target.value) as Seed)}>
          <option value="all">All seeds</option>{data.seeds.map(seed=><option key={seed}>{seed}</option>)}</select></label>
        <label>Budget <select aria-label="Budget filter" value={filter.budget} onChange={e=>changeFilter('budget',Number(e.target.value) as Budget)}>
          {(version==='V1'?[1,3,5]:V2_BUDGETS).map(n=><option value={n} key={n}>{n} passes</option>)}</select></label>
        {showFilters && <><label>Family <select aria-label="Corruption family filter" value={filter.family} onChange={e=>changeFilter('family',e.target.value as Filters['family'])}>
          <option value="all">All families</option>{Object.keys(data.families).map(f=><option key={f}>{f}</option>)}</select></label><button className="plain-link" onClick={()=>{setFilter(DEFAULT);setPolicy('');}}>Reset filters</button></>}
      </div>
      {notice&&<div className="notice" role="status"><Check size={15}/>{notice}<button aria-label="Dismiss notification" onClick={()=>setNotice('')}><X size={15}/></button></div>}
      {view==='Research Overview'&&<>{narrative}{metrics()}{timeline}<div className="two-up">
        <Card title="Evaluation completion" detail={version==='V1'?'V1 inference and steward scoring':'Filtered scope · sealed condition shards'} extra={<GaugeIcon size={17}/>}><Gauge value={verified} total={items.length}/><Gate done={!!result}/></Card>{budgets}
      </div>{policyPanel()}{version==='V1'&&threshold}{heat}{forestPanel}</>}
      {view==='Experiments'&&<>{metrics()}{timeline}<Card title="Verification and scoring gate"><Gate done={!!result}/><p className="footnote">{version==='V1'?'Archival source: accepted Task 07 evaluation aggregates.':'Static Task 15 verification records as of '+receiptTime+'.'}</p></Card></>}
      {view==='Model Comparison'&&<>{policyPanel()}{version==='V1'&&threshold}{budgets}</>}
      {view==='Compute Budgets'&&<>{metrics()}{budgets}<Card title="Forward-pass accounting" detail="Each logical budget includes the identity view."><div className="budget-grid">{(version==='V1'?[1,3,5]:V2_BUDGETS).map(b=>
        <button key={b} aria-pressed={filter.budget===b} onClick={()=>changeFilter('budget',b as Budget)}><b>{120*b}</b><span>{b} passes/image</span></button>)}</div><p className="footnote">Logical passes per 120-image chunk. Measured cache work is logged once for shared views.</p></Card>{policyPanel()}</>}
      {view==='Corruption Analysis'&&heat}
      {view==='Statistical Analysis'&&<>{forestPanel}{transfer}{pending&&<Card title="V1 archival contrast" detail="Global V1 reference · all eight conditions and three seeds · independent of V2 filters." extra={compareControl}><Forest effects={data.v1.effects} adjusted={adjusted}/></Card>}</>}
      {view==='Ablation Studies'&&(version==='V1'?threshold:<>
        {filter.budget===3?policyPanel('Registered three-pass attribution',summaries.filter(r=>['benefit','help_only','entropy_only'].includes(r.policy))):
          <Card title="Three-pass ablations"><button className="soft-button" onClick={()=>changeFilter('budget',3)}>Show three-pass results</button></Card>}
        <Card title="What the ablations test"><ul className="method-list">
          <li>Signed utility versus help-only with the same fitted predictor.</li>
          <li>Full identity features versus an entropy-only signed predictor.</li>
        </ul></Card>{data.v2&&<V2Diagnostics result={data.v2} models={models}/>}</>)}
      {view==='Interactive Demo'&&<Demo key={filter.budget} initial={filter.budget}/>}
      {view==='Execution Evidence'&&<Runtime snapshot={data}/>}
      {view==='Reports & Reproducibility'&&<Reports snapshot={data}/>}
      <footer className="workspace-footer"><span><LockKeyhole size={13}/> {version} · Evaluation snapshot</span><span>Aggregate research data only</span></footer>
    </main>
    <aside className="activity" aria-label="Research activity">
      <div className="activity-head"><div><Activity size={17}/><h2>Evidence log</h2></div><Tag>Static</Tag></div>
      <div className="activity-filters" aria-label="Activity category">{CATEGORIES.map(c=><button key={c} aria-pressed={category===c} onClick={()=>setCategory(c)}>{c}</button>)}</div>
      <div className="feed-heading">RECORDED EVENTS</div>
      <div className="feed">{activity.map(item=>{const Icon=item.category==='Experiments'?Clock3:item.category==='Checkpoints'?Cpu:item.category==='Verification'?ShieldCheck:BarChart3;return <button key={item.title} onClick={()=>changeTab(item.target)} className="feed-item">
        <span className={'event-icon '+item.category.toLowerCase()}><Icon size={15}/></span>
        <span><b>{item.title}</b><span>{item.text}</span><small>{item.stamp}</small></span>
        <ArrowRight size={13} className="feed-arrow"/>
      </button>;})}
      {!activity.length&&<p className="feed-empty">No recorded {category.toLowerCase()} events for {version}.</p>}</div>
      <div className="activity-foot"><CircleHelp size={16}/><div><b>{version==='V1'?'Task 07 · archival release':receiptTime}</b><span>{version==='V1'?'Source: accepted V1 aggregates':'Source: Task 15 verification records'}</span></div></div>
    </aside>
  </div>;
}

function App() {
  const [data,setData]=useState<Snapshot|null>(null);
  const [error,setError]=useState('');
  const [attempt,setAttempt]=useState(0);
  useEffect(()=>{
    const controller=new AbortController();
    setError('');
    fetch(import.meta.env.BASE_URL+'research.json',{signal:controller.signal,cache:'no-store'})
      .then(response=>{if(!response.ok)throw new Error('The local research snapshot could not be read.');return response.json();})
      .then(value=>setData(snapshot(value)))
      .catch(err=>{if(err.name!=='AbortError')setError(err instanceof Error?err.message:'Unable to load the local snapshot.');});
    return ()=>controller.abort();
  },[attempt]);
  if(error)return <div className="startup"><Empty title="Research snapshot unavailable" text={error}/><p>Generate the snapshot with <code>python tools/build_data.py</code>.</p><button className="primary-button" onClick={()=>setAttempt(n=>n+1)}>Retry</button></div>;
  if(!data)return <div className="startup" role="status">Loading the local research snapshot…</div>;
  return <Console data={data}/>;
}

createRoot(document.getElementById('root')!).render(<App/>);
