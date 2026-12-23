// Packs the Sentinel code, its model and the page into one file that works by double-clicking, with no internet.
// node si/pilot/build.mjs
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const read = p => fs.readFileSync(new URL(p, import.meta.url), 'utf8');
export const OUT = new URL('../real-scan-check.html', import.meta.url);
export function build() {
  const names = [...read('../sentinel-core.js').matchAll(/^export (?:const|function) (\w+)/gm)].map(m => m[1]);
  const plain = s => s.replace(/^export /gm, ''), model = JSON.stringify(JSON.parse(read('../model/sentinel-v1.json')));
  const js = [
    `const S = (() => {\n${plain(read('../sentinel-core.js'))}\nreturn { ${names.join(', ')} };\n})();`,
    plain(read('pilot.js')).replace(/^import .*\n/m, ''),
    `start(${model});`,
  ].join('\n').replace(/<\/script/gi, '<\\/script');
  return read('template.html').replace('/*SCRIPT*/', () => '// Built by si/pilot/build.mjs. Edit si/pilot/, not this file.\n' + js);
}
if (process.argv[1] === fileURLToPath(import.meta.url)) { fs.writeFileSync(OUT, build()); console.log('wrote si/real-scan-check.html'); }
