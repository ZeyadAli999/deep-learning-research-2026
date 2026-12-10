
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const profile = await mkdtemp(join(tmpdir(),'shiftlab-browser-'));
const reviewed = process.argv.includes('--reviewed');
const captures = process.env.SHIFTLAB_CAPTURE_DIR || 'screenshots';
await mkdir(captures,{recursive:true});
const chrome = spawn(process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', [
  '--headless=new','--hide-scrollbars','--disable-background-networking','--remote-debugging-port=43216',
  '--user-data-dir='+profile,'about:blank',
], { windowsHide: true, stdio: 'ignore'});
const pause = (ms) => new Promise(r => setTimeout(r, ms));
try {
  let page;
  for(let i=0;i<40 && !page;i++){
    try{ page=(await (await fetch('http://127.0.0.1:43216/json')).json()).find(p=>p.type==='page'); }
    catch { await pause(250); }
  }
  assert.ok(page,'Chrome devtools ready');
  const ws=new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{ws.onopen=resolve; ws.onerror=reject;});
  const events=[], requests=new Map();
  let next=0;
  ws.onmessage=({data})=>{
    const m=JSON.parse(data);
    if (m.id) { const q=requests.get(m.id); requests.delete(m.id); if(m.error) q.reject(m.error); else q.resolve(m.result); }
    else if(m.method==='Runtime.exceptionThrown'||(m.method==='Log.entryAdded' && ['error','warning'].includes(m.params.entry.level)))events.push(m);
  };
  const call=(method,params={})=>new Promise((resolve,reject)=>{
    const id=++next; requests.set(id,{resolve,reject}); ws.send(JSON.stringify({id,method,params}));
  });
  const evaluate=async expression=>{
    const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    assert.ok(!r.exceptionDetails,expression);
    return r.result.value;
  };
  const scope=(name)=>evaluate('Array.from(document.querySelectorAll("nav button")).find(b=>b.innerText.includes('+JSON.stringify(name)+')).click()');
  const click=(selector)=>evaluate('document.querySelector('+JSON.stringify(selector)+').click()');
  const choose=(label,value)=>evaluate('(()=>{const e=document.querySelector('+JSON.stringify('select[aria-label="'+label+'"]')+');e.value='+JSON.stringify(value)+';e.dispatchEvent(new Event("change",{bubbles:true}));})()');
  async function size(width,height) {
    await call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});
    await pause(120);
    const {body,view}=await evaluate('({body:document.documentElement.scrollWidth,view:innerWidth})');
    assert.ok(body<=view,'No viewport overflow at '+width+'px: '+body);
  }
  async function capture(name, section) {
    await evaluate('document.fonts.ready.then(()=>'+(section?
      'document.querySelector('+JSON.stringify(section)+').scrollIntoView()':'window.scrollTo(0,0)')+')');
    await pause(130);
    const {data}=await call('Page.captureScreenshot',{format:'jpeg',quality:89,captureBeyondViewport:false});
    await writeFile(join(captures,'task19-'+name+'.jpg'),Buffer.from(data,'base64'));
  }
  await call('Runtime.enable'); await call('Log.enable'); await call('Page.enable');
  await size(1440,1000);
  await call('Page.navigate',{url:'http://127.0.0.1:43215/'});
  for(let i=0;i<50&&!await evaluate('!!document.querySelector("main h1")');i++) await pause(150);
  const has=text=>evaluate('document.body.innerText.includes('+JSON.stringify(text)+')');
  assert.ok(await has('From Uncertainty to Predicted Benefit'));
  if (reviewed) {
    assert.ok(await has('450 / 450'));
    assert.ok(await has('16.20M'));
    assert.ok(await has('67.2 min recorded'));
  } else {
    assert.ok(await has('Primary effect pending'));
    assert.ok(!await has('Transfer across corruption types'));
  }
  assert.ok(await has('Static snapshot'));
  assert.equal(await evaluate('document.querySelector("[aria-label=\'Budget filter\']").value'),'3');
  await call('Input.dispatchKeyEvent',{type:'keyDown',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
  assert.equal(await evaluate('document.activeElement.className'),'skip');
  await call('Input.dispatchKeyEvent',{type:'keyUp',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
  await evaluate('document.activeElement.blur()');
  await capture('desktop');
  await size(820,1050);
  await capture('tablet');
  await size(390,960);
  await capture('mobile');
  if (reviewed) await capture('mobile-results','.metrics');
  await click('button[aria-label="Open navigation"]'); assert.ok(await has('Interactive Demo'));
  await scope('Interactive Demo');
  for(let b=1;b<=5;b++){
    await evaluate('document.querySelectorAll(".demo-top button")['+(b-1)+'].click()');
    assert.ok(await has((b*120)+' logical passes'));
    assert.ok(await has((b-1)*30+' of 120 images upgraded'));
  }
  await size(1440,1000);
  await click('.demo-top button:nth-child(3)');
  await capture('method');
  if (reviewed) {
    await scope('Statistical Analysis');
    assert.equal(await evaluate('document.querySelectorAll(".forest-row").length'),2);
    assert.ok(await has('−0.154')); assert.ok(await has('−0.105'));
    assert.ok(await has('Transfer across corruption types'));
    assert.ok(await has('+0.6352')); assert.ok(await has('+0.3468'));
    assert.equal(await evaluate('Array.from(document.querySelectorAll(".forest-row svg")).filter(svg=>Array.from(svg.querySelectorAll("text")).some(t=>t.textContent==="0")).length'),2);
    await capture('v2-effects');
    await click('.card-head .segmented button:nth-child(2)');
    assert.ok(await has('Unadjusted 95%') && await has('-0.196') && await has('-0.133'));
    await click('.card-head .segmented button:nth-child(1)');
    await choose('Model filter','mobilenetv2-05');
    assert.equal(await evaluate('document.querySelectorAll(".forest-row").length'),1);
    await scope('Model Comparison');
    await choose('Seed filter','41'); await choose('Budget filter','2');
    assert.ok(await has('MobileNetV2-0.5 · seed 41 · all evaluated corruptions · 2 passes/image'));
    for (const budget of [1,2,3,4,5]) {
      await choose('Budget filter',String(budget));
      assert.equal(await evaluate('document.querySelectorAll(".scores tbody tr").length'),
        budget===1||budget===5?1:budget===3?8:6);
    }
    await choose('Budget filter','3');
    await scope('Ablation Studies');
    assert.ok(await has('Help only') && await has('Entropy-only predictor'));
    assert.ok(await has('Calibration and oracle headroom') && await has('1.7897') && await has('0.02464'));
    await click('summary');
    assert.ok(await has('Mean predicted benefit') && await has('Mean observed benefit'));
    await capture('v2-diagnostics','[aria-label="MobileNetV2-0.5 reliability bins"]');
    await size(390,960);
    const axV2=await call('Accessibility.getFullAXTree');
    assert.ok(axV2.nodes.some(n=>n.role?.value==='region' && n.name?.value==='MobileNetV2-0.5 oracle headroom'));
    assert.ok(!axV2.nodes.some(n=>!n.ignored && ['button','combobox','link'].includes(n.role?.value) && !n.name?.value));
    await size(1440,1000);
    await scope('Corruption Analysis');
    assert.equal(await evaluate('document.querySelectorAll(".heat button:not(:disabled)").length'),75);
    await scope('Execution Evidence');
    assert.ok(await has('Completed V2 execution')); assert.ok(await has('67.2 min')); assert.ok(await has('16.2M'));
    await capture('v2-execution');
  }
  await click('.study-toggle button:nth-child(2)');
  await scope('Model Comparison');
  assert.ok(await has('72.264%')); assert.ok(await has('72.059%'));
  await click('.scores tbody .plain-link'); assert.ok(await has('24 aggregate cells'));
  await choose('Budget filter','5'); assert.ok(await has('5 passes/image')); assert.ok(!await has('24 aggregate cells'));
  await choose('Budget filter','3');
  await scope('Corruption Analysis');
  const available=await evaluate('document.querySelectorAll(".heat button:not(:disabled)").length');
  assert.equal(available,8); await click('.heat button:not(:disabled)'); assert.ok(await has('3 aggregate cells'));
  await scope('Statistical Analysis');
  assert.ok(await has('Sample SD')); assert.ok(await has('0.639')); assert.ok(await has('0.550'));
  await capture('v1-effects');
  await click('.card-head .segmented button:nth-child(2)'); assert.ok(await has('Unadjusted 95%'));
  const ax=await call('Accessibility.getFullAXTree');
  const unnamed=ax.nodes.filter(n=>!n.ignored && ['button','combobox','link'].includes(n.role?.value) && !n.name?.value);
  assert.equal(unnamed.length,0,'Named interactive elements on statistical view');
  assert.equal(events.length,0,JSON.stringify(events));
  console.log('Browser checks passed at 1440×1000, 820×1050 and 390×960. Keyboard skip link, accessible names, demo quotas, V1 policy/condition drills and interval toggles passed. '+
    (reviewed?'Official V2 statistics, matched filters and execution evidence passed.':'The V2 trust gate remained closed.')+' No console warnings or errors.');
  ws.close();
} finally { chrome.kill(); }
