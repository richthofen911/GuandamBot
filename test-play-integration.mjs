import {readFile} from 'node:fs/promises';
import {runExternalAI} from 'file:///C:/Users/angel/Projects/guandancomp/packages/server/src/externalAI.ts';
const cases = JSON.parse(await readFile(new URL('./crates/guandan-core/tests/fixtures/golden.json',import.meta.url),'utf8'));
const chosen = [];
for (const kind of ['play','tribute','return']) { const found = cases.filter(x => x.kind === kind && x.view?.myDuty !== 'none'); chosen.push(...found.slice(0,kind === 'play' ? 3 : 1)); }
for (const item of chosen) {
  const result = await new Promise(resolve => runExternalAI({baseUrl:process.env.GUANDAM_TEST_URL || 'http://127.0.0.1:8788/v1',model:'guandambot-champion',apiKey:'',timeoutMs:30000},item.view,resolve));
  console.log(JSON.stringify({kind:item.kind,duty:item.view.myDuty,result}));
  if (!result) process.exitCode = 1;
}
if (chosen.length < 5) { console.error(`Only ${chosen.length} cases found`); process.exitCode=1; }
