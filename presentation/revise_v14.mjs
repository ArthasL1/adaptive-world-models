/** Apply the agreed v15 edits to the teammate's local v14 PowerPoint. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'presentation/CSCI5150_Few_Shot_Dynamics_Adaptation_v14.pptx');
const build = path.join(root, '.local/pptx-v15');
const expectedSource = '1066f146bc36f4d4281c6cb71375088cdeee40eae68b9a4d6c03946efe398695';
const bytes = await fs.readFile(source);
if (createHash('sha256').update(bytes).digest('hex') !== expectedSource) {
  throw new Error('The v14 source changed. Review the new source before applying this revision.');
}
if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const {FileBlob, PresentationFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (deck.slides.items.length !== 14) throw new Error('Expected fourteen source slides.');
const inspected = await deck.inspect({kind: 'textbox', maxChars: 100000});
const records = inspected.records;
function replaceAt(index, before, after) {
  const matches = records.filter(r => r.slideIndex === index && r.text === before);
  if (matches.length !== 1) throw new Error(`Expected one text anchor on source slide ${index + 1}: ${before}`);
  deck.resolve(matches[0].id).text.replace(before, after);
}
replaceAt(2, 'How MAML Learns a Starting Point', 'MAML: Model-Agnostic Meta-Learning');
replaceAt(6,
  'Same model and source data. 984,000 matched source draws per method and seed. H100 uses source normalization.\nError bars show SD across 3 seeds, each averaged over 3 trajectory collections.',
  'H100 = step-100 normalized mean squared state error. Same model/data; 984,000 full source draws/method/seed.\nSource-only normalization. Error bars: SD over 3 trained seeds, each averaged over 3 collections.');
for (let old = 2; old <= 14; old++) {
  if (old === 4) continue;
  const current = old > 4 ? old - 1 : old;
  replaceAt(old - 1, `${old}/14`, `${current}/13`);
}
deck.slides.items[12].speakerNotes.text = deck.slides.items[12].speakerNotes.text.replace('on slide 12', 'on slide 11');
deck.slides.items[13].speakerNotes.text = deck.slides.items[13].speakerNotes.text
  .replace('Slides 8 and 11 contain the complete results.', 'Slides 7 and 10 contain the complete results.')
  .replace('The 14-slide talk', 'The 13-slide talk')
  .replace('Slide 12 explains the prediction horizon and slide 13 summarizes the findings.', 'Slide 11 explains the prediction horizon and slide 12 summarizes the findings.');
deck.slides.keep(Array.from({length: 14}, (_, i) => i).filter(i => i !== 3));
await fs.mkdir(path.join(build, 'rendered'), {recursive: true});
await (await PresentationFile.exportPptx(deck)).save(path.join(build, 'candidate.pptx'));
for (let pass = 0; pass < 4; pass++) {
  for (let i = 0; i < deck.slides.items.length; i++) {
    const png = await deck.slides.items[i].export({format: 'png'});
    if (pass === 3) await fs.writeFile(path.join(build, 'rendered', `slide-${i + 1}.png`), new Uint8Array(await png.arrayBuffer()));
  }
}
const titles = [
  'Few-Shot Dynamics Adaptation for State-Based World Models with MAML',
  'Can a world model adapt when the physics changes?',
  'MAML: Model-Agnostic Meta-Learning',
  'Few-shot adaptation on one unseen function',
  'MAML vs. Fine-Tuning on Sine Curves',
  'Cartpole Results with 100 Adaptation Transitions',
  'Cartpole Results with 20 and 100 Transitions',
  'Reacher with 300 vs. 1,500 Source Updates',
  'Reacher: MAML vs. Fine-Tuning on Out-of-Range Tasks',
  'Reacher: Full Comparison Across Task Groups',
  'One-Step and 100-Step Predictions Favor Different Models',
  'Conclusion',
  'Thank you / Questions',
];
const notes = deck.slides.items.map((s, i) => ({number: i + 1, title: titles[i], notes: s.speakerNotes.text}));
await fs.writeFile(path.join(root, 'presentation/speaker_notes_v15.json'), JSON.stringify({source: path.basename(source), source_sha256: expectedSource, slides: notes}, null, 2) + '\n');
const script = ['# English presentation script, version 15', '',
  'This 13-slide script follows the revised teammate deck. Narration is retained from version 14, with page references updated. Embedded timing targets remain provisional.', '',
  'Complete speaker notes and sources are preserved in `speaker_notes_v15.json` and the PowerPoint. The closing notes also retain the question preparation.', ''];
for (const record of notes) {
  const narration = record.notes.split(/\n(?:Sources?:|# Questions and short answers)/)[0].trim();
  script.push(`## Slide ${record.number}: ${record.title}`, '', narration, '');
}
await fs.writeFile(path.join(root, 'presentation/speaker_script_v15.md'), script.join('\n'));
console.log(JSON.stringify({slides: deck.slides.items.length, candidate: path.join(build, 'candidate.pptx'), sourceSha256: expectedSource}));
