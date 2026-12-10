import { useState } from 'react';
import { ChartNoAxesCombined, CircleHelp, LockKeyhole, ShieldCheck } from 'lucide-react';
import { MODEL, PALETTE, POLICY, fmt, mean, signed, type Cell, type Effect } from './data';

export function Gauge({ value, total }: { value: number; total: number }) {
  const ratio = total ? value / total : 0;
  return <div className="gauge">
    <svg viewBox="0 0 252 137" aria-label={value + ' of ' + total + ' shards verified'} role="img">
      <path d="M24 112 A102 102 0 0 1 228 112" fill="none" stroke="#e6eeec" strokeWidth="15" strokeLinecap="round" />
      <path d="M24 112 A102 102 0 0 1 228 112" fill="none" stroke="#137f73" strokeWidth="15"
        strokeLinecap="round" pathLength="100" strokeDasharray={Math.max(0, ratio * 100) + ' 100'} opacity={ratio ? 1 : 0}/>
      {Array.from({length: 13}, (_, i) => {
        const angle = Math.PI * i / 12;
        const x = (r: number) => 126 - Math.cos(angle)*r;
        const y = (r: number) => 112 - Math.sin(angle)*r;
        return <line key={i} x1={x(78)} x2={x(i % 3 === 0 ? 69 : 74)} y1={y(78)} y2={y(i % 3 === 0 ? 69 : 74)} stroke="#a4b5b1" />;
      })}
      <text x="126" y="100" textAnchor="middle" className="gauge-number">{Math.round(ratio * 100)}%</text>
      <text x="126" y="119" textAnchor="middle" className="gauge-note">{value} / {total} shards verified</text>
    </svg>
  </div>;
}

export function Empty({ title, text, locked = false }: {title: string; text: string; locked?: boolean}) {
  const Icon = locked ? LockKeyhole : ChartNoAxesCombined;
  return <div className="empty"><span><Icon size={21}/></span><strong>{title}</strong><p>{text}</p></div>;
}

export function Curve({ cells, scope }: { cells: Cell[]; scope: 'V1' | 'V2' }) {
  const [hidden, setHidden] = useState<string[]>([]);
  const first = scope === 'V1' ? ['identity', 'fixed_three', 'fixed_five'] : ['fixed'];
  const groups = scope === 'V1' ? [
    { id: 'fixed_curve', label: 'Fixed views', policies: first },
    { id: 'entropy_rank', label: 'Entropy rank', policies: ['entropy_rank'] },
    { id: 'random_expected', label: 'Expected random', policies: ['random_expected'] },
  ] : ['fixed','entropy','random','benefit','confidence','margin'].map(id => ({ id, label: POLICY[id], policies: [id] }));
  const all = groups.map((g, i) => ({
    ...g, color: PALETTE[i], points: [1,2,3,4,5].flatMap(b => {
      const shared = scope === 'V2' && (b === 1 || b === 5) ? ['fixed'] : g.policies;
      const y = mean(cells.filter(r => shared.includes(r.policy) && r.passes === b).map(r => r.accuracy));
      return y === null ? [] : [{b, y}];
    })
  })).filter(g => g.points.length);
  if (!all.length) return <Empty title="No scored points in this view" text="Choose a populated evaluation scope." locked={scope === 'V2'} />;
  const ys = all.flatMap(g => g.points.map(p => p.y));
  const min = Math.max(0, Math.floor(Math.min(...ys) - 0.2));
  const max = Math.min(100, Math.max(min + 1, Math.ceil(Math.max(...ys) + 0.2)));
  const px = (b: number) => 43 + (b - 1) * 79;
  const py = (n: number) => 119 - (n - min) * 102 / (max - min);
  return <div className="curve">
    <div className="axis-caption">Accuracy (%)</div>
    <svg viewBox="0 0 382 155" role="img" aria-label="Accuracy by logical passes per image">
      {Array.from({length: 4}, (_, i) => min + i * (max-min) / 3).map(n =>
        <g key={n}><line x1="43" x2="360" y1={py(n)} y2={py(n)} className="gridline"/><text x="33" y={py(n)+4} textAnchor="end" className="axis">{fmt(n, 1)}</text></g>)}
      {[1,2,3,4,5].map(b => <text key={b} x={px(b)} y="139" textAnchor="middle" className="axis">{b}</text>)}
      {all.filter(g => !hidden.includes(g.id)).map(g => <g key={g.id}>
        {g.points.length > 1 && <polyline fill="none" stroke={g.color} strokeWidth="2.6" strokeLinejoin="round"
          points={g.points.map(p => px(p.b) + ',' + py(p.y)).join(' ')}/>}
        {g.points.filter(p => scope !== 'V2' || g.id === 'fixed' || (p.b !== 1 && p.b !== 5)).map(p => <circle key={p.b} cx={px(p.b)} cy={py(p.y)} r="4.8" fill={g.color} stroke="white" strokeWidth="1.5" tabIndex={0} aria-label={g.label + ', ' + p.b + ' passes, ' + fmt(p.y, 3) + '%'}>
          <title>{g.label} · {p.b} passes/image · {fmt(p.y, 3)}%</title></circle>)}
      </g>)}
    </svg>
    <div className="axis-title">Logical passes / image</div>
    <div className="legend buttons">{all.map(g => <button key={g.id} aria-pressed={!hidden.includes(g.id)} onClick={() =>
      setHidden(prev => prev.includes(g.id) ? prev.filter(k => k !== g.id) : [...prev, g.id])}>
      <i style={{background: g.color}}/>{g.label}</button>)}</div>
  </div>;
}

export function Forest({ effects, adjusted }: { effects: Effect[]; adjusted: boolean }) {
  if (!effects.length) return <Empty locked title="Paired effects pending" text="Intervals will appear after the locked steward analysis." />;
  return <div className="forest">
    {effects.map(row => {
      const ci = adjusted ? row.adjusted : row.ci;
      const extent = Math.max(...effects.filter(e => e.unit === row.unit).flatMap(e =>
        [Math.abs(e.estimate), ...e.seeds.map(Math.abs), ...(adjusted ? e.adjusted : e.ci).map(Math.abs)]), 0.1) * 1.12;
      const tick = Math.floor(extent * 100) / 100;
      const x = (v: number) => 155 + 137*v/extent;
      return <div className="forest-row" key={row.model+row.name}>
        <div><b>{row.name}</b><span>{MODEL[row.model]} · {row.unit}</span></div>
        <svg viewBox="0 0 310 52" role="img" aria-label={MODEL[row.model] + ', ' + signed(row.estimate,3) + ' ' + row.unit + ', interval ' + ci.map(x => fmt(x,3)).join(' to ') + ', dotted line at zero'}>
          <line x1="18" x2="292" y1="23" y2="23" className="gridline"/><line x1="155" x2="155" y1="3" y2="36" stroke="#9aaea9" strokeDasharray="3 3"/>
          <line x1={x(ci[0])} x2={x(ci[1])} y1="23" y2="23" stroke="#7654bb" strokeWidth="3"/>
          {ci.map((v, i) => <line key={i} x1={x(v)} x2={x(v)} y1="17" y2="29" stroke="#7654bb" strokeWidth="2"/>)}
          {row.seeds.map((v, i) => <circle key={i} cx={x(v)} cy="23" r="3.2" fill="white" stroke="#60429b"/>)}
          <circle cx={x(row.estimate)} cy="23" r="5" fill="#7654bb" stroke="#fff"><title>{signed(row.estimate,3)} [{ci.map(v=>fmt(v,3)).join(', ')}] {row.unit}</title></circle>
          {[-tick, 0, tick].map(v => <text key={v} x={x(v)} y="46" textAnchor="middle" className="axis">{v ? signed(v,2) : '0'}</text>)}
        </svg>
        <div className="mono">{signed(row.estimate,3)} <small>[{ci.map(v=>fmt(v,3)).join(', ')}]</small></div>
        <div className="forest-seeds"><span>Sample SD {fmt(row.sd, 3)} {row.unit}</span>
          {row.seeds.map((value, i) => <span key={i}>Seed {[17,41,83][i]} <b>{signed(value,3)}</b></span>)}</div>
      </div>;
    })}
    <p className="footnote"><CircleHelp size={14}/> {adjusted ? 'Bonferroni-adjusted 97.5% intervals' : 'Unadjusted 95% intervals'} from the paired chunk bootstrap, conditional on the fitted models and registered conditions. Sample SD describes variation across the three training seeds.</p>
  </div>;
}

export function Gate({ done }: {done: boolean}) {
  return <div className={'gate ' + (done ? 'passed' : '')}><ShieldCheck size={17}/><div><b>{done ? 'Registered results available' : 'Steward gate closed'}</b>
    <span>{done ? 'Full-matrix seal verification recorded' : 'Scoring follows independent verification of all 450 shards'}</span></div></div>;
}
