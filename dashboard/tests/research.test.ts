import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { allocate, coverage, csv, DEFAULT, policySummary, selectCells, SIM, snapshot, V2_BUDGETS } from '../src/data.ts';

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
