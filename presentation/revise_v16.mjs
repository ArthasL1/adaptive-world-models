/** Replace the V16 world-model page with an original state-dynamics illustration. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'presentation/CSCI5150_Few_Shot_Dynamics_Adaptation_v16.pptx');
const sourceSha = 'd138d41b40d7663d65460dcfe3a2659e2fd7b5182bc46a09f238e69140375c18';
if (createHash('sha256').update(await fs.readFile(source)).digest('hex') !== sourceSha) throw new Error('Review the changed V16 source before revising.');
if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const {FileBlob, PresentationFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (deck.slides.items.length !== 14) throw new Error('Expected fourteen source slides.');
const record = JSON.parse(await fs.readFile(path.join(root, 'presentation/world_model_slide_v17.json'), 'utf8'));
const previousNotes = JSON.parse(await fs.readFile(path.join(root, 'presentation/speaker_notes_v16.json'), 'utf8')).slides;
const slide = deck.slides.items[2];
const layout = JSON.parse(await (await slide.export({format: 'layout'})).text());
const ids = layout.elements.filter(e => e.editable !== false && e.kind !== 'tableCell').map(e => e.id);
if (ids.length) deck.delete(ids);
slide.size = {width: 960, height: 600};
slide.background.fill = '#FFFFFF';
const purple = '#722C72';
function text(value, x, y, w, h, size = 24, ink = '#171717', bold = false) {
  const box = slide.shapes.add({geometry: 'textbox', name: value.slice(0, 90), position: {left: x, top: y, width: w, height: h}, fill: 'none', line: {fill: 'none', width: 0}});
  box.text = value;
  box.text.style = {typeface: 'Palatino Linotype', fontSize: size, color: ink, bold};
  box.text.insets = 0;
  return box;
}
async function image(file, x, y, w, h, alt, crop) {
  return slide.images.add({blob: new Uint8Array(await fs.readFile(path.join(root, file))), contentType: 'image/png', alt, fit: crop ? 'cover' : 'contain', position: {left: x, top: y, width: w, height: h}, ...(crop ? {crop} : {})});
}

slide.shapes.add({geometry: 'rect', name: 'CUHK purple title band', position: {left: 0, top: 0, width: 960, height: 50}, fill: purple, line: {fill: purple, width: 0}});
slide.shapes.add({geometry: 'rect', name: 'CUHK gold accent', position: {left: 0, top: 0, width: 52.34, height: 50}, fill: '#C69422', line: {fill: '#C69422', width: 0}});
await image('presentation/template_assets/cuhk_logo.png', 897.41, 4.13, 58.17, 42.01, 'Original CUHK crest', {left: 0.22912, right: 0.24527, top: 0, bottom: 0.3047});
text(record.title, 63, 12, 825, 36, 26.67, '#FFFFFF');
text('3/14', 882, 565, 58, 27, 15.56, purple);
text('A state-based world model predicts the next physical state\nfrom the current state and action.', 60, 78, 840, 65, 24);
text('Published example of a state-based dynamics model', 60, 153, 840, 30, 19, '#555555');
await image('presentation/figures/forward_dynamics_original.png', 60, 190, 840, 232.93, 'Original Figure 5 upper network detail from Byravan et al.: measured physical observations and an action produce a predicted next observation');
text('Physical state: positions,\nangles and velocities.', 60, 440, 405, 62, 23);
text('Changed physics can reduce accuracy:\nweaker motors or greater damping.', 500, 440, 405, 62, 23);
text('Can we adapt with just 20 or 100 new motion examples?', 60, 517, 840, 35, 25, purple, true);
text('Original Figure 5 (top, network detail): Byravan et al. (2021), arXiv:2110.03363.\nThe published architecture illustrates state prediction; our experiments use a shared residual MLP.', 58, 558, 804, 38, 13.33, '#555555');
slide.speakerNotes.text = `${record.script}\n\nDelivery cue: ${record.cue}\n\nSources:\n${record.sources.join('\n')}\n\n${record.note}`;

const build = path.join(root, '.local/pptx-v17');
await fs.mkdir(path.join(build, 'rendered'), {recursive: true});
await (await PresentationFile.exportPptx(deck)).save(path.join(build, 'candidate.pptx'));
for (let pass = 0; pass < 4; pass++) {
  for (let i = 0; i < deck.slides.items.length; i++) {
    const png = await deck.slides.items[i].export({format: 'png'});
    if (pass === 3) await fs.writeFile(path.join(build, 'rendered', `slide-${i + 1}.png`), new Uint8Array(await png.arrayBuffer()));
  }
}
const notes = deck.slides.items.map((s, i) => ({number: i + 1, title: i === 2 ? record.title : previousNotes[i].title, notes: s.speakerNotes.text}));
await fs.writeFile(path.join(root, 'presentation/speaker_notes_v17.json'), JSON.stringify({source: path.basename(source), source_sha256: sourceSha, slides: notes}, null, 2) + '\n');
const lines = ['# English presentation script, version 17', '',
  'This 14-slide draft introduces Cartpole and Reacher, state-based world models under physical change, and MAML on slides 2-4. Timing remains provisional.', '',
  'Complete notes and source attribution are preserved in `speaker_notes_v17.json` and the PowerPoint. Slides 8 and 11 contain the full result tables. The closing notes retain question preparation.', ''];
let words = 0;
for (const item of notes) {
  const narration = item.notes.split(/\n(?:Sources?:|# Questions and short answers)/)[0].trim();
  lines.push(`## Slide ${item.number}: ${item.title}`, '', narration, '');
  words += narration.split(/\n\nDelivery cue:|\nDelivery cue:/)[0].split(/\s+/).length;
}
await fs.writeFile(path.join(root, 'presentation/speaker_script_v17.md'), lines.join('\n'));
console.log(JSON.stringify({slides: deck.slides.items.length, approximateSpokenWords: words, candidate: path.join(build, 'candidate.pptx')}));
