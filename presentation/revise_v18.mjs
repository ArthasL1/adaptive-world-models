/** Revise the conclusion while preserving the current V18 deck and teammate notes. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'presentation/CSCI5150_Few_Shot_Dynamics_Adaptation_v18.pptx');
const sourceSha = '8a076f614616f8820bbfcc311b6ed9348059d55ef34210cf3e8e0029d2f3dd9f';
if (createHash('sha256').update(await fs.readFile(source)).digest('hex') !== sourceSha) throw new Error('Review the changed V18 source before revising.');
if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const {FileBlob, PresentationFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (deck.slides.items.length !== 14) throw new Error('Expected fourteen source slides.');
const content = JSON.parse(await fs.readFile(path.join(root, 'presentation/conclusion_v19.json'), 'utf8'));
const previous = JSON.parse(await fs.readFile(path.join(root, 'presentation/speaker_notes_v18.json'), 'utf8')).slides;
const build = path.join(root, '.local/pptx-v19');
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
const slide = deck.slides.items[12];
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
slide.shapes.add({geometry: 'rect', name: 'CUHK purple title band', position: {left: 0, top: 0, width: 960, height: 50}, fill: purple, line: {fill: purple, width: 0}});
slide.shapes.add({geometry: 'rect', name: 'CUHK gold accent', position: {left: 0, top: 0, width: 52.34, height: 50}, fill: '#C69422', line: {fill: '#C69422', width: 0}});
slide.images.add({blob: new Uint8Array(await fs.readFile(path.join(root, 'presentation/template_assets/cuhk_logo.png'))), contentType: 'image/png', alt: 'Original CUHK crest', fit: 'cover', position: {left: 897.41, top: 4.13, width: 58.17, height: 42.01}, crop: {left: 0.22912, right: 0.24527, top: 0, bottom: 0.3047}});
text(content.title, 63, 12, 825, 36, 26.67, '#FFFFFF');
text('13/14', 882, 565, 58, 27, 15.56, purple);
text(content.headline, 60, 78, 840, 38, 25, purple, true);
text(content.positive_control, 60, 121, 840, 30, 22);

const table = slide.tables.add({rows: 3, columns: 2, left: 60, top: 171, width: 840, height: 168, columnWidths: [500, 340], values: content.table});
table.borders.assign({style: 'solid', fill: '#DFD7DF', width: 0.8});
table.cells.block({row: 0, column: 0, rowCount: 3, columnCount: 2}).assign({fill: '#FFFFFF', textStyle: {typeface: 'Palatino Linotype', fontSize: 23, color: '#171717'}, margins: {left: 12, right: 10, top: 12, bottom: 8}});
table.cells.block({row: 0, column: 0, rowCount: 1, columnCount: 2}).assign({fill: purple, textStyle: {typeface: 'Palatino Linotype', fontSize: 21, color: '#FFFFFF', bold: true}, margins: {left: 12, right: 10, top: 5, bottom: 5}});
table.cells.block({row: 1, column: 1, rowCount: 2, columnCount: 1}).assign({fill: '#F3EAF4', textStyle: {fontSize: 25, color: purple, bold: true}});
table.rows[0].height = 64;
table.rows[1].height = 52;
table.rows[2].height = 52;
text(content.table_note, 60, 347, 840, 26, 17, '#555555');
text(content.conditions, 60, 390, 840, 32, 22);
text(content.boundary, 60, 427, 840, 30, 20, '#555555');
text(content.implication, 60, 482, 840, 64, 24, purple, true);
text('Sources: final test summaries and report. Full dynamics results: slides 8 and 11.', 58, 561, 804, 30, 13.33, '#555555');
slide.speakerNotes.text = `${content.script}\n\nDelivery cue: ${content.cue}\n\nSources:\n${content.sources.join('\n')}\n\n${content.note}`;

const horizon = deck.slides.items[11];
horizon.speakerNotes.text = horizon.speakerNotes.text
  .replace(' Across the study, MAML demonstrates useful few-shot adaptation in sine regression and improves selected Cartpole and Reacher predictions at K=100. Support size, source training, and prediction horizon shape where those benefits appear.', '')
  .replace('Then advance to the conclusion to compare the adaptation budgets across Cartpole and Reacher.', 'Then advance to the conclusion to connect the demonstrated gains, their conditions, and the evaluation lesson for world models.');
await (await PresentationFile.exportPptx(deck)).save(path.join(build, 'candidate.pptx'));
await renderAll(path.join(build, 'rendered'));
const notes = deck.slides.items.map((s, i) => ({number: i + 1, title: previous[i].title, notes: s.speakerNotes.text}));
await fs.writeFile(path.join(root, 'presentation/speaker_notes_v19.json'), JSON.stringify({source: path.basename(source), source_sha256: sourceSha, slides: notes}, null, 2) + '\n');
const lines = ['# English presentation script, version 19', '',
  'This 14-slide draft introduces Cartpole and Reacher, state-based world models under physical change, and MAML on slides 2-4. The conclusion connects the demonstrated gains, their conditions, and evaluation at the intended prediction horizon. Timing remains provisional.', '',
  'Complete notes and source attribution are preserved in `speaker_notes_v19.json` and the PowerPoint. Slides 8 and 11 contain the full result tables. The closing notes retain question preparation.', ''];
let words = 0;
for (const item of notes) {
  const narration = item.notes.split(/\n(?:Sources?:|# Questions and short answers)/)[0].trim();
  lines.push(`## Slide ${item.number}: ${item.title}`, '', narration, '');
  words += narration.split(/\n\nDelivery cue:|\nDelivery cue:/)[0].split(/\s+/).length;
}
await fs.writeFile(path.join(root, 'presentation/speaker_script_v19.md'), lines.join('\n'));
console.log(JSON.stringify({slides: notes.length, approximateSpokenWords: words, candidate: path.join(build, 'candidate.pptx')}));
