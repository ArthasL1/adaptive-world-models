/** Build the three-page v16 opening from v15 without changing result evidence. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'presentation/CSCI5150_Few_Shot_Dynamics_Adaptation_v15.pptx');
const sourceSha = '0d437c1cb237bc1d49fa16635acb0ade719e8fc00c0f1aedf1e4c9409e6ced6c';
if (createHash('sha256').update(await fs.readFile(source)).digest('hex') !== sourceSha) throw new Error('Review the changed v15 source before revising.');
if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const {FileBlob, PresentationFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (deck.slides.items.length !== 13) throw new Error('Expected thirteen source slides.');
const opening = JSON.parse(await fs.readFile(path.join(root, 'presentation/opening_v16.json'), 'utf8')).slides;
const oldNotes = JSON.parse(await fs.readFile(path.join(root, 'presentation/speaker_notes_v15.json'), 'utf8')).slides;
const images = Object.fromEntries(await Promise.all([
  'presentation/template_assets/cuhk_logo.png',
  'presentation/figures/cartpole_environment.png',
  'presentation/figures/reacher_environment.png',
  'presentation/figures/maml_figure1.png',
  'presentation/figures/world_model_schematic.png',
].map(async p => [p, new Uint8Array(await fs.readFile(path.join(root, p)))])));
const color = {purple: '#722C72', gold: '#C69422', teal: '#00828D', ink: '#171717', gray: '#555555'};
function text(slide, value, x, y, w, h, size = 24, ink = color.ink, bold = false) {
  const box = slide.shapes.add({geometry: 'textbox', name: value.slice(0, 90), position: {left: x, top: y, width: w, height: h}, fill: 'none', line: {fill: 'none', width: 0}});
  box.text = value;
  box.text.style = {typeface: 'Palatino Linotype', fontSize: size, color: ink, bold};
  box.text.insets = 0;
  return box;
}
function image(slide, file, x, y, w, h, alt, crop) {
  return slide.images.add({blob: images[file], contentType: 'image/png', alt, fit: crop ? 'cover' : 'contain', position: {left: x, top: y, width: w, height: h}, ...(crop ? {crop} : {})});
}
async function clear(slide) {
  const layout = JSON.parse(await (await slide.export({format: 'layout'})).text());
  const ids = layout.elements.filter(e => e.editable !== false && e.kind !== 'tableCell').map(e => e.id);
  if (ids.length) deck.delete(ids);
  slide.size = {width: 960, height: 600};
  slide.background.fill = '#FFFFFF';
}
function header(slide, title, number, footnote) {
  slide.shapes.add({geometry: 'rect', name: 'CUHK purple title band', position: {left: 0, top: 0, width: 960, height: 50}, fill: color.purple, line: {fill: color.purple, width: 0}});
  slide.shapes.add({geometry: 'rect', name: 'CUHK gold accent', position: {left: 0, top: 0, width: 52.34, height: 50}, fill: color.gold, line: {fill: color.gold, width: 0}});
  image(slide, 'presentation/template_assets/cuhk_logo.png', 897.41, 4.13, 58.17, 42.01, 'Original CUHK crest', {left: 0.22912, right: 0.24527, top: 0, bottom: 0.3047});
  text(slide, title, 63, 12, 825, 36, 26.67, '#FFFFFF');
  text(slide, `${number}/14`, 882, 565, 58, 27, 15.56, color.purple);
  text(slide, footnote, 58, 558, 804, 38, 13.33, color.gray);
}

// Preserve all result pages and renumber their existing footers in place.
const inspected = await deck.inspect({kind: 'textbox', maxChars: 100000});
for (let old = 4; old <= 13; old++) {
  const matches = inspected.records.filter(r => r.slideIndex === old - 1 && r.text === `${old}/13`);
  if (matches.length !== 1) throw new Error(`Missing footer on source slide ${old}`);
  deck.resolve(matches[0].id).text.replace(`${old}/13`, `${old + 1}/14`);
}
const benchmark = deck.slides.items[1];
const maml = deck.slides.items[2];
await clear(benchmark);
await clear(maml);
const world = deck.slides.insert({after: 1, background: {fill: '#FFFFFF'}}).slide;
world.size = {width: 960, height: 600};

header(benchmark, opening[0].title, 2,
  'Direct renders from the project environments in DeepMind Control Suite (Tassa et al., 2018).\nMeasured states include positions, angles and velocities.');
text(benchmark, 'Two control benchmarks with different physical dynamics.', 60, 79, 840, 45, 24);
text(benchmark, 'Cartpole', 60, 141, 400, 32, 25, color.purple, true);
text(benchmark, 'Reacher', 500, 141, 400, 32, 25, color.purple, true);
image(benchmark, 'presentation/figures/cartpole_environment.png', 60, 177, 400, 240, 'Direct rendering of the project Cartpole simulator');
image(benchmark, 'presentation/figures/reacher_environment.png', 500, 177, 400, 240, 'Direct rendering of the project Reacher simulator');
text(benchmark, 'Move the cart to swing up\nand balance the pole.', 60, 429, 400, 62, 23);
text(benchmark, 'Move a two-joint arm\nto reach a target.', 500, 429, 400, 62, 23);
text(benchmark, 'What motion will each action produce?', 60, 509, 840, 35, 25, color.purple, true);

header(world, opening[1].title, 3,
  'Original visual architecture: Ha and Schmidhuber (2018), World Models. worldmodels.github.io\nDynamics adaptation motivation: Nagabandi et al. (2019). Our study evaluates observed-state prediction.');
text(world, 'World models learn how environments respond to actions.\nTheir predictions can support planning and control.', 60, 76, 840, 65, 24);
image(world, 'presentation/figures/world_model_schematic.png', 40, 163, 480, 352.2, 'Unmodified original World Models architecture: visual encoding and predictive memory support a separate controller');
text(world, 'Our state-based model', 555, 174, 355, 35, 25, color.purple, true);
text(world, 'Predict future physical states\nfrom states and actions.', 555, 217, 350, 68, 23);
text(world, 'When physics changes', 555, 323, 355, 35, 25, color.purple, true);
text(world, 'Weaker motors or more damping\ncan reduce prediction accuracy.', 555, 366, 350, 90, 23);
text(world, 'Can we adapt with just 20 or 100 new motion examples?', 60, 517, 840, 35, 25, color.purple, true);

header(maml, opening[2].title, 4,
  'Original Figure 1: Finn, Abbeel, and Levine (2017), ICML. proceedings.mlr.press/v70/finn17a');
text(maml, 'MAML trains our dynamics predictor to adapt quickly.', 60, 78, 840, 39, 25, color.purple, true);
image(maml, 'presentation/figures/maml_figure1.png', 45, 145, 540, 298.01, 'Original MAML Figure 1: a shared starting point can adapt toward different task optima');
text(maml, 'Inner loop', 625, 167, 285, 35, 25, color.purple, true);
text(maml, 'Adapt a model copy\non a few transitions.', 625, 211, 285, 72, 23);
text(maml, 'Outer loop', 625, 312, 285, 35, 25, color.purple, true);
text(maml, 'Improve the shared start\nusing prediction error\nafter adaptation.', 625, 356, 285, 100, 23);
text(maml, 'θ: shared starting weights. θ*: task optima.\n∇L: gradients of the task losses.', 60, 447, 550, 55, 20);
text(maml, 'Pretraining fits pooled data.\nMAML optimizes prediction after adaptation.', 60, 503, 840, 48, 21, color.purple, true);

function openingNotes(record) {
  return `${record.script}\n\nDelivery cue: ${record.cue}\n\nSources:\n${record.sources.join('\n')}\n\n${record.note}`;
}
for (const record of opening) deck.slides.items[record.number - 1].speakerNotes.text = openingNotes(record);
deck.slides.items[6].speakerNotes.text = deck.slides.items[6].speakerNotes.text.replace('shown for Reacher on slide 9.', 'shown for Reacher on slide 10.');
deck.slides.items[12].speakerNotes.text = deck.slides.items[12].speakerNotes.text.replace('on slide 11', 'on slide 12');
deck.slides.items[12].speakerNotes.text = deck.slides.items[12].speakerNotes.text.replace(
  'Closing cue: Point across each row. With 20 examples, fine-tuning has the lower mean error at step 100. With 100, MAML reduces mean error by 24.85% for combined Cartpole changes and 10.68% for out-of-range Reacher tasks after extended training.\nThe evaluation example on slide 12 explains why the main comparison uses step 100.',
  'Our study identifies when MAML helps a state-based world model adapt. With twenty target examples, ordinary fine-tuning gives lower hundred-step mean error in our final physical benchmarks. With one hundred examples, MAML improves mean error by twenty-four point eight five percent for combined Cartpole changes and ten point six eight percent for out-of-range Reacher tasks after extended training. Together with the sine-regression result, these comparisons show that the benefit depends on the task family, support budget, and source training. The horizon comparison on slide 12 also shows why we must evaluate predictions over the timescale of intended use.\n\nDelivery cue: Read the two support budgets across the table, then close on the conditions for useful adaptation.');
deck.slides.items[13].speakerNotes.text = deck.slides.items[13].speakerNotes.text
  .replace('Slides 7 and 10 contain the complete results.', 'Slides 8 and 11 contain the complete results.')
  .replace('The 13-slide talk is planned for eight minutes. Slide 11 explains the prediction horizon and slide 12 summarizes the findings.', 'The 14-slide draft introduces the benchmarks, world-model adaptation, and MAML on slides 2-4. Slide 12 explains the prediction horizon and slide 13 summarizes the findings. Timing remains provisional.');
const budget = deck.slides.items[8];
budget.speakerNotes.text = budget.speakerNotes.text.replace(
  'Extended-budget MAML reduces its hundred-step mean error by forty-seven point four to sixty-six point two percent relative to its own three-hundred-budget models. That range covers three task groups and two support budgets.',
  'For out-of-range tasks with one hundred adaptation transitions, MAML mean error falls from zero point five six eight to zero point two six nine, a fifty-two point seven percent reduction relative to its own three-hundred-budget model. Across all three task groups and both support budgets, the mean-error reduction ranges from forty-seven point four to sixty-six point two percent.');

const build = path.join(root, '.local/pptx-v16');
await fs.mkdir(path.join(build, 'rendered'), {recursive: true});
await (await PresentationFile.exportPptx(deck)).save(path.join(build, 'candidate.pptx'));
for (let pass = 0; pass < 4; pass++) {
  for (let i = 0; i < deck.slides.items.length; i++) {
    const png = await deck.slides.items[i].export({format: 'png'});
    if (pass === 3) await fs.writeFile(path.join(build, 'rendered', `slide-${i + 1}.png`), new Uint8Array(await png.arrayBuffer()));
  }
}
const titles = [oldNotes[0].title, ...opening.map(s => s.title), ...oldNotes.slice(3).map(s => s.title)];
const notes = deck.slides.items.map((s, i) => ({number: i + 1, title: titles[i], notes: s.speakerNotes.text}));
await fs.writeFile(path.join(root, 'presentation/speaker_notes_v16.json'), JSON.stringify({source: path.basename(source), source_sha256: sourceSha, slides: notes}, null, 2) + '\n');
const lines = ['# English presentation script, version 16', '',
  'This 14-slide draft introduces Cartpole and Reacher, world models under physical change, and MAML on slides 2-4. Timing remains provisional.', '',
  'Complete notes and source attribution are preserved in `speaker_notes_v16.json` and the PowerPoint. Slides 8 and 11 contain the full result tables. The closing notes retain question preparation.', ''];
let words = 0;
for (const item of notes) {
  const narration = item.notes.split(/\n(?:Sources?:|# Questions and short answers)/)[0].trim();
  lines.push(`## Slide ${item.number}: ${item.title}`, '', narration, '');
  words += narration.split(/\n\nDelivery cue:|\nDelivery cue:/)[0].split(/\s+/).length;
}
await fs.writeFile(path.join(root, 'presentation/speaker_script_v16.md'), lines.join('\n'));
console.log(JSON.stringify({slides: deck.slides.items.length, approximateSpokenWords: words, candidate: path.join(build, 'candidate.pptx')}));
