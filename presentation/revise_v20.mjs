/** Introduce benchmark goals before the world-model prediction approach. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'presentation/CSCI5150_Few_Shot_Dynamics_Adaptation_v20.pptx');
const sourceSha = 'cfdf42b56bca41bada4075e2aa02469d52150024179d892a30fe8f789c160795';
if (createHash('sha256').update(await fs.readFile(source)).digest('hex') !== sourceSha) throw new Error('Review the changed V20 source before revising.');
if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const {FileBlob, PresentationFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (deck.slides.items.length !== 14) throw new Error('Expected fourteen source slides.');
const opening = JSON.parse(await fs.readFile(path.join(root, 'presentation/opening_v21.json'), 'utf8')).slides;
const previous = JSON.parse(await fs.readFile(path.join(root, 'presentation/speaker_notes_v20.json'), 'utf8')).slides;
const build = path.join(root, '.local/pptx-v21');
async function renderAll(folder) {
  await fs.mkdir(folder, {recursive: true});
  for (let pass = 0; pass < 4; pass++) {
    for (let i = 0; i < deck.slides.items.length; i++) {
      const png = await deck.slides.items[i].export({format: 'png'});
      if (pass === 3) await fs.writeFile(path.join(folder, `slide-${i + 1}.png`), new Uint8Array(await png.arrayBuffer()));
    }
  }
}
await renderAll(path.join(build, 'source-rendered'));
const inspection = await deck.inspect({kind: 'textbox,image', maxChars: 100000});
await fs.writeFile(path.join(build, 'source-inspect.json'), JSON.stringify(inspection, null, 2));
const benchmark = deck.slides.items[1];
const world = deck.slides.items[2];
for (const [index, slide] of [[2, benchmark], [3, world]]) {
  await fs.writeFile(path.join(build, `source-slide-${index}.json`), await (await slide.export({format: 'layout'})).text());
}
function anchor(index, text) {
  const found = inspection.records.filter(r => r.slideIndex === index && r.text === text);
  if (found.length !== 1) throw new Error(`Expected a unique text anchor: ${text}`);
  return found[0].id;
}
function remove(index, value) { deck.delete([anchor(index, value)]); }
function text(slide, value, x, y, w, h, size = 22, ink = '#171717', bold = false) {
  const box = slide.shapes.add({geometry: 'textbox', name: value.slice(0, 90), position: {left: x, top: y, width: w, height: h}, fill: 'none', line: {fill: 'none', width: 0}});
  box.text = value;
  box.text.style = {typeface: 'Palatino Linotype', fontSize: size, color: ink, bold};
  box.text.insets = 0;
  return box;
}
const [task, prediction] = opening;
for (const value of [
  'Two control benchmarks with different physical dynamics.',
  'Move the cart to swing up\nand balance the pole.',
  'Move a two-joint arm\nto reach a target.',
  'What motion will each action produce?',
  'Direct renders from the project environments in DeepMind Control Suite (Tassa et al., 2018).\nMeasured states include positions, angles and velocities.',
  'Cartpole', 'Reacher',
]) remove(1, value);
const images = benchmark.images.items.filter(im => Math.abs(im.frame.width - 400) < 0.1 && Math.abs(im.frame.height - 240) < 0.1);
if (images.length !== 2) throw new Error('Expected two original simulator renders.');
for (const im of images) im.frame = {...im.frame, top: 158};
text(benchmark, task.background, 60, 79, 840, 34, 24);
text(benchmark, 'Cartpole', 60, 122, 400, 32, 25, '#722C72', true);
text(benchmark, 'Reacher', 500, 122, 400, 32, 25, '#722C72', true);
text(benchmark, task.cartpole_goal, 60, 411, 400, 31, 22);
text(benchmark, task.reacher_goal, 500, 411, 400, 31, 22);
text(benchmark, task.cartpole_challenge, 60, 450, 400, 55, 21);
text(benchmark, task.reacher_challenge, 500, 450, 400, 55, 21);
text(benchmark, task.transition, 60, 521, 840, 32, 23, '#722C72', true);
text(benchmark, task.footer, 58, 565, 804, 27, 13.33, '#555555');
const headline = anchor(2, 'A state-based world model predicts the next physical state\nfrom the current state and action.');
deck.resolve(headline).text.replace('A state-based world model predicts the next physical state\nfrom the current state and action.', prediction.headline);
for (const content of opening) {
  deck.slides.items[content.number - 1].speakerNotes.text = `${content.script}\n\nDelivery cue: ${content.cue}\n\nSources:\n${content.sources.join('\n')}\n\n${content.note}`;
}
for (const [index, slide] of [[2, benchmark], [3, world]]) {
  await fs.writeFile(path.join(build, `revised-slide-${index}.json`), await (await slide.export({format: 'layout'})).text());
}
await (await PresentationFile.exportPptx(deck)).save(path.join(build, 'candidate.pptx'));
await renderAll(path.join(build, 'rendered'));
const notes = deck.slides.items.map((s, i) => ({number: i + 1, title: previous[i].title, notes: s.speakerNotes.text}));
await fs.writeFile(path.join(root, 'presentation/speaker_notes_v21.json'), JSON.stringify({source: path.basename(source), source_sha256: sourceSha, slides: notes}, null, 2) + '\n');
const lines = ['# English presentation script, version 21', '',
  'This 14-slide draft introduces the benchmark control goals and challenges, world models as one established approach, the dynamics prediction component under physical change, and MAML on slides 2-4. The conclusion connects the demonstrated gains, their conditions, and evaluation at the intended prediction horizon. Timing remains provisional.', '',
  'Complete notes and source attribution are preserved in `speaker_notes_v21.json` and the PowerPoint. Slides 8 and 11 contain the full result tables. The closing notes retain question preparation.', ''];
let words = 0;
for (const item of notes) {
  const narration = item.notes.split(/\n(?:Sources?:|# Questions and short answers)/)[0].trim();
  lines.push(`## Slide ${item.number}: ${item.title}`, '', narration, '');
  words += narration.split(/\n\nDelivery cue:|\nDelivery cue:/)[0].split(/\s+/).length;
}
await fs.writeFile(path.join(root, 'presentation/speaker_script_v21.md'), lines.join('\n'));
console.log(JSON.stringify({slides: notes.length, approximateSpokenWords: words, candidate: path.join(build, 'candidate.pptx')}));
