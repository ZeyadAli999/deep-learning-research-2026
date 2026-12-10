export type Version = 'V1' | 'V2';
export type Model = 'resnet20' | 'mobilenetv2-05';
export type Scope = Model | 'all';
export type Seed = 17 | 41 | 83;
export type Budget = 1 | 2 | 3 | 4 | 5;
export type Family = 'Noise' | 'Blur' | 'Weather' | 'Digital';
export type Status = 'verified' | 'queued' | 'pending';
export type Cell = {
  model: Model; seed: Seed; corruption: string; severity: number; policy: string;
  passes: number; accuracy: number; helpful: number; harmful: number; deviation: number;
};
export type Effect = {
  name: string; model: Model; unit: string; estimate: number; sd: number;
  seeds: number[]; ci: [number, number]; adjusted: [number, number];
};
export type Results = { cells: Cell[]; effects: Effect[] };
type Segment = {model: Model; seed: Seed; shards: number; seconds: number; forwards: number};
type Diagnostics = {
  bins: {bin: number; count: number; prediction: number | null; outcome: number | null}[];
  events: {event: 'help' | 'harm'; prevalence: number; brier: number}[];
  budgets: {budget: Budget; oracle: number; actual: number; headroom: number}[];
};
export type ReviewedResults = Results & {
  reviewedAt: string; manifestSha: string; segments: Segment[]; verifiedShards: number;
  diagnostics: Record<Model, Diagnostics>;
};
export type Stage = { model: Model; seed: Seed; status: Status };
export type Snapshot = {
  schema: 1; snapshot: string; lock: string; seeds: Seed[]; families: Record<Family, string[]>;
  v1: Results; v2: ReviewedResults | null; stages: Stage[]; gpuMinutes: number | null; gpuUpperBound: number | null; v1ActualForwards: number;
  v2ActualForwards: number;
  runtime: { seconds: number; gpu: string; peakMiB: number; date: string; queueSeconds: number } | null;
};
export type Filters = { model: Scope; seed: Seed | 'all'; budget: Budget; family: Family | 'all' };
export const DEFAULT: Filters = { model: 'all', seed: 'all', budget: 3, family: 'all' };
export const MODEL: Record<Model, string> = { resnet20: 'ResNet-20', 'mobilenetv2-05': 'MobileNetV2-0.5' };
export const POLICY: Record<string, string> = {
  identity: 'Identity', fixed_three: 'Fixed-three', fixed_five: 'Fixed-five', entropy_rank: 'Entropy rank',
  random_expected: 'Expected random', clean_cutoff: 'Clean threshold', noise_cutoff: 'Noise threshold',
  fixed: 'Fixed TTA', entropy: 'Entropy rank', random: 'Expected random', confidence: 'Confidence rank',
  margin: 'Margin rank', benefit: 'Signed benefit', help_only: 'Help only', entropy_only: 'Entropy-only predictor',
};
export const V2_POLICIES = ['fixed', 'random', 'entropy', 'confidence', 'margin', 'benefit', 'help_only', 'entropy_only'];
export const V2_BUDGETS = [1, 2, 3, 4, 5] as const;
export const PALETTE = ['#127e73', '#3679c9', '#7654bb', '#b76c12', '#64748b', '#9d4d85'];
export const fmt = (n: number, digits = 2) => n.toFixed(digits);
export const signed = (n: number, digits = 2) => (n > 0 ? '+' : n < 0 ? '−' : '') + fmt(Math.abs(n), digits);
export const human = (s: string) => s.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase());
export const count = (n: number) => n.toLocaleString('en-US');
export const mean = (xs: number[]) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;

export function snapshot(value: unknown): Snapshot {
  const input = value as Snapshot | null;
  if (!input || input.schema !== 1 || !Array.isArray(input.v1?.cells) ||
      input.v1.cells.length !== 168 || !Array.isArray(input.stages) || input.stages.length !== 6 ||
      !input.families || Object.values(input.families).flat().length !== 15 || (!input.v2 && !input.runtime)) {
    throw new Error('The local research snapshot is missing or incompatible.');
  }
  if (input.v2 !== null && (!input.v2 || !/^[0-9a-f]{64}$/.test(input.v2.manifestSha) ||
      !Number.isFinite(Date.parse(input.v2.reviewedAt)) || input.v2.cells?.length !== 9900 ||
      input.v2.effects?.length !== 2 || input.v2.verifiedShards !== 450 ||
      !Array.isArray(input.v2.segments) || !input.v2.diagnostics)) throw new Error('The reviewed V2 dashboard snapshot is invalid.');
  return input;
}

export function selectCells(data: Snapshot, version: Version, filters: Filters, ignoreBudget = false) {
  const results = version === 'V1' ? data.v1 : data.v2;
  return (results?.cells || []).filter((row) =>
    (filters.model === 'all' || filters.model === row.model) &&
    (filters.seed === 'all' || filters.seed === row.seed) &&
    (ignoreBudget || filters.budget === row.passes) &&
    (filters.family === 'all' || data.families[filters.family].includes(row.corruption)));
}

export function coverage(data: Snapshot, filters: Filters) {
  const types = filters.family === 'all' ? Object.values(data.families).flat() : data.families[filters.family];
  const stages = data.stages.filter((s) =>
    (filters.model === 'all' || s.model === filters.model) && (filters.seed === 'all' || s.seed === filters.seed));
  const items = stages.flatMap((s) => types.flatMap((type) =>
    [1, 2, 3, 4, 5].map((severity) => ({ ...s, type, severity }))));
  return { items, stages, verified: items.filter((r) => r.status === 'verified').length };
}

export function policySummary(cells: Cell[]) {
  const groups = new Map<string, Cell[]>();
  for (const row of cells) {
    const key = JSON.stringify([row.model, row.passes, row.policy]);
    const group = groups.get(key);
    if (group) group.push(row);
    else groups.set(key, [row]);
  }
  return Array.from(groups.values(), (rows) => {
    const {model, policy, passes} = rows[0];
    return {model, policy, passes, accuracy: mean(rows.map(r => r.accuracy))!,
      helpful: mean(rows.map(r => r.helpful))!, harmful: mean(rows.map(r => r.harmful))!,
      deviation: mean(rows.map(r => r.deviation))!, n: rows.length};
  });
}

const SOURCE_NOISE = new Set(['gaussian_noise', 'shot_noise']);
const V1_TYPES = new Set(['motion_blur', 'defocus_blur', 'pixelate', 'jpeg_compression']);

export function transferSummary(cells: Cell[], model: Model) {
  const ranked = cells.filter(row => row.model === model && row.passes === 3);
  const key = (row: Cell) => [row.seed, row.corruption, row.severity].join('/');
  const entropy = new Map(ranked.filter(row => row.policy === 'entropy')
    .map(row => [key(row), row.accuracy]));
  const groups = {source: [] as number[], newTypes: [] as number[], familiar: [] as number[]};
  for (const row of ranked.filter(row => row.policy === 'benefit')) {
    const baseline = entropy.get(key(row));
    if (baseline === undefined) continue;
    const group = SOURCE_NOISE.has(row.corruption) ? 'source'
      : V1_TYPES.has(row.corruption) ? 'familiar' : 'newTypes';
    groups[group].push(row.accuracy - baseline);
  }
  return {source: mean(groups.source), newTypes: mean(groups.newTypes), familiar: mean(groups.familiar)};
}

export type SimRow = { id: string; entropy: number; help: number; harm: number };
export const SIM = Array.from({ length: 12 }, (_, i): SimRow => ({
  id: String(i + 1).padStart(2, '0'),
  entropy: [1.93,1.74,0.82,1.29,1.67,0.94,0.67,1.15,1.52,0.55,1.84,0.73][i],
  help: [12,22,31,10,19,27,20,8,25,12,15,24][i] / 100,
  harm: [25,6,5,9,11,6,19,4,11,1,13,5][i] / 100,
}));
export function allocate(rows: SimRow[], budget: Budget, policy: 'entropy' | 'benefit') {
  const slots = rows.length * (budget - 1) / 4;
  if (!Number.isInteger(slots) || slots < 0 || slots > rows.length) throw new Error('Budget must allocate whole images');
  const rank = (row: SimRow) => policy === 'entropy' ? row.entropy : row.help - row.harm;
  const ranked = [...rows].sort((a, b) => rank(b) - rank(a) || a.id.localeCompare(b.id));
  const selected = new Set(ranked.slice(0, slots).map((row) => row.id));
  return { selected, slots, total: rows.length + 4 * selected.size };
}

export function csv(rows: Record<string, string | number>[]) {
  if (!rows.length) return '';
  const keys = Object.keys(rows[0]);
  const escape = (v: string | number) => '"' + String(v).replaceAll('"', '""') + '"';
  return [keys.join(','), ...rows.map((row) => keys.map((key) => escape(row[key])).join(','))].join('\r\n');
}
