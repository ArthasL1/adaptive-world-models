/** Remove the repeated comparison from the conclusion and spoken narration. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'presentation/CSCI5150_Few_Shot_Dynamics_Adaptation_v19.pptx');
const sourceSha = '2fb9a0cd4d56b279bf4ef89115301e1fb7c871ceb78a329119c7710e9328bc06';
if (createHash('sha256').update(await fs.readFile(source)).digest('hex') !== sourceSha) throw new Error('Review the changed V19 source before revising.');
if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const {FileBlob, PresentationFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (deck.slides.items.length !== 14) throw new Error('Expected fourteen source slides.');
const content = JSON.parse(await fs.readFile(path.join(root, 'presentation/conclusion_v20.json'), 'utf8'));
const previous = JSON.parse(await fs.readFile(path.join(root, 'presentation/speaker_notes_v19.json'), 'utf8')).slides;
const build = path.join(root, '.local/pptx-v20');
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
const boundary = 'At K = 20, fine-tuning has lower mean H100 in both benchmarks.';
const inspection = await deck.inspect({kind: 'textbox', maxChars: 100000});
const matches = inspection.records.filter(r => r.slideIndex === 12 && r.text === boundary);
if (matches.length !== 1) throw new Error('Expected exactly one conclusion comparison sentence.');
deck.delete([matches[0].id]);
deck.slides.items[12].speakerNotes.text = `${content.script}\n\nDelivery cue: ${content.cue}\n\nSources:\n${content.sources.join('\n')}\n\n${content.note}`;
await (await PresentationFile.exportPptx(deck)).save(path.join(build, 'candidate.pptx'));
await renderAll(path.join(build, 'rendered'));
const notes = deck.slides.items.map((s, i) => ({number: i + 1, title: previous[i].title, notes: s.speakerNotes.text}));
await fs.writeFile(path.join(root, 'presentation/speaker_notes_v20.json'), JSON.stringify({source: path.basename(source), source_sha256: sourceSha, slides: notes}, null, 2) + '\n');
const lines = ['# English presentation script, version 20', '',
  'This 14-slide draft introduces Cartpole and Reacher, state-based world models under physical change, and MAML on slides 2-4. The conclusion connects the demonstrated gains, their conditions, and evaluation at the intended prediction horizon. Timing remains provisional.', '',
  'Complete notes and source attribution are preserved in `speaker_notes_v20.json` and the PowerPoint. Slides 8 and 11 contain the full result tables. The closing notes retain question preparation.', ''];
let words = 0;
for (const item of notes) {
  const narration = item.notes.split(/\n(?:Sources?:|# Questions and short answers)/)[0].trim();
  lines.push(`## Slide ${item.number}: ${item.title}`, '', narration, '');
  words += narration.split(/\n\nDelivery cue:|\nDelivery cue:/)[0].split(/\s+/).length;
}
await fs.writeFile(path.join(root, 'presentation/speaker_script_v20.md'), lines.join('\n'));
console.log(JSON.stringify({slides: notes.length, approximateSpokenWords: words, candidate: path.join(build, 'candidate.pptx')}));
