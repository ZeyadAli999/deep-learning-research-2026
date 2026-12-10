import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { allocate, coverage, csv, DEFAULT, policySummary, selectCells, SIM, snapshot, transferSummary, V2_BUDGETS } from '../src/data.ts';

const data = snapshot(JSON.parse(readFileSync(new URL('../public/research.json', import.meta.url),'utf8')));

test('the V1 scored snapshot preserves the registered entropy gain', () => {
  const gain = data.v1.effects.find(r=>r.unit==='pp')!;
  assert.ok(Math.abs(gain.estimate-0.6388888888888897)<1e-12);
  assert.ok(gain.adjusted[0]>0);
  const budget3 = selectCells(data,'V1',{...DEFAULT,budget:3});
  const rank = policySummary(budget3).find(row=>row.policy==='entropy_rank')!;
  assert.equal(rank.n,24);
  assert.equal(rank.passes,3);
  assert.ok(Math.abs(rank.accuracy-72.05902777777777)<1e-10);
});

test('unscored V2 results remain absent and coverage filters retain denominators', () => {
  if (!data.v2) {
    assert.deepEqual(selectCells(data,'V2',DEFAULT),[]);
    assert.deepEqual(policySummary([]),[]);
  }
  const matrix = coverage(data,DEFAULT);
  assert.equal(matrix.items.length,450);
  const resnet17 = coverage(data,{...DEFAULT,model:'resnet20',seed:17,family:'Blur'});
  assert.equal(resnet17.items.length,20);
  assert.equal(resnet17.verified,20);
});

test('both synthetic policies spend exactly the requested budgets', () => {
  for (const budget of V2_BUDGETS) {
    for(const policy of ['entropy','benefit'] as const) {
      const result=allocate(SIM,budget,policy);
      assert.equal(result.total,budget*SIM.length);
      assert.equal(result.selected.size,SIM.length*(budget-1)/4);
    }
  }
  assert.notDeepEqual(allocate(SIM,3,'entropy').selected,allocate(SIM,3,'benefit').selected);
});

test('allocation is deterministic on ties and refuses fractional selections', () => {
  const tied = SIM.map(r=>({...r,entropy:1}));
  assert.deepEqual([...allocate(tied,2,'entropy').selected],['01','02','03']);
  assert.throws(()=>allocate(SIM.slice(0,11),2,'entropy'));
});

test('rejects malformed input and serializes quotes in CSV', () => {
  assert.throws(()=>snapshot({schema:1,v1:{cells:[]}}));
  assert.equal(csv([{policy:'A,"B"',accuracy:72}]),'policy,accuracy\r\n"A,""B""","72"');
  assert.equal(csv([]),'');
});

test('policy summaries never pool budgets or architectures', () => {
  const base = selectCells(data,'V1',DEFAULT).find(r=>r.policy==='fixed_three')!;
  const rows = [
    {...base,policy:'fixed',accuracy:60},
    {...base,policy:'fixed',accuracy:62,seed:41 as const},
    {...base,policy:'fixed',accuracy:95,passes:5},
    {...base,policy:'fixed',accuracy:40,model:'mobilenetv2-05' as const},
  ];
  assert.deepEqual(policySummary(rows).map(({model,passes,accuracy,n})=>[model,passes,accuracy,n]),[
    ['resnet20',3,61,2],['resnet20',5,95,1],['mobilenetv2-05',3,40,1],
  ]);
});

test('three-pass comparison is default and archival scopes retain precise baselines', () => {
  assert.equal(DEFAULT.budget,3);
  const selected = selectCells(data,'V1',{...DEFAULT,model:'resnet20',seed:17,family:'Blur'});
  assert.equal(selected.length,12);
  assert.ok(selected.every(r=>r.model==='resnet20' && r.passes===3 && r.seed===17));
  const all = policySummary(selectCells(data,'V1',DEFAULT));
  const score = (key: string)=>all.find(r=>r.policy===key)!.accuracy;
  assert.ok(score('fixed_three') > score('entropy_rank'));
  assert.ok(score('entropy_rank') > score('random_expected'));
});

test('rejects a V2 snapshot lacking reviewed provenance', () => {
  assert.throws(()=>snapshot({...data,v2:{cells:[],effects:[]}}),/reviewed V2/);
});

test('transfer contrasts pair seeds and conditions at budget three within a backbone', () => {
  const base = selectCells(data,'V1',DEFAULT).find(r=>r.policy==='fixed_three')!;
  const rows = [
    {...base,corruption:'gaussian_noise',policy:'benefit',accuracy:62},
    {...base,corruption:'gaussian_noise',policy:'entropy',accuracy:60},
    {...base,corruption:'impulse_noise',policy:'benefit',accuracy:59},
    {...base,corruption:'impulse_noise',policy:'entropy',accuracy:60},
    {...base,corruption:'motion_blur',policy:'benefit',accuracy:57},
    {...base,corruption:'motion_blur',policy:'entropy',accuracy:60},
    {...base,corruption:'gaussian_noise',policy:'benefit',accuracy:100,passes:5},
    {...base,corruption:'shot_noise',policy:'benefit',accuracy:100,seed:41 as const},
    {...base,corruption:'impulse_noise',policy:'entropy',accuracy:99,model:'mobilenetv2-05' as const},
  ];
  assert.deepEqual(transferSummary(rows,'resnet20'),{source:2,newTypes:-1,familiar:-3});
  assert.deepEqual(transferSummary(rows,'mobilenetv2-05'),{source:null,newTypes:null,familiar:null});
});

test('official snapshot retains the adverse effects and reviewed diagnostics', {skip: !data.v2}, () => {
  const scored = data.v2!;
  assert.equal(scored.manifestSha, '948be7d4de9ea9858fe29f0a3eace05d0249eef9437063cfae3b7848eef6af15');
  assert.equal(data.runtime,null);
  assert.equal(data.gpuMinutes,67.2);
  assert.equal(data.v2ActualForwards,16_200_000);
  assert.deepEqual(scored.effects.map(r=>[r.estimate.toFixed(6),...r.adjusted.map(v=>v.toFixed(6))]),[
    ['-0.154218','-0.202572','-0.106377'],['-0.104835','-0.136934','-0.073456'],
  ]);
  for (const [model, headroom, brier] of [
    ['resnet20','1.9461','0.02560'],['mobilenetv2-05','1.7897','0.02464'],
  ] as const) {
    const {bins,budgets,events}=scored.diagnostics[model];
    assert.equal(bins.reduce((n,r)=>n+r.count,0),972_000);
    assert.equal(budgets.find(r=>r.budget===3)?.headroom.toFixed(4),headroom);
    assert.equal(events.find(r=>r.event==='help')?.brier.toFixed(5),brier);
  }
});
