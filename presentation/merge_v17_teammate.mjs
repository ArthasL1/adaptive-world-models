/** Merge the teammate's shortened narration into the current V17 presentation. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const inputs = {
  base: {file: 'CSCI5150_Few_Shot_Dynamics_Adaptation_v14.pptx', sha256: '1066f146bc36f4d4281c6cb71375088cdeee40eae68b9a4d6c03946efe398695'},
  current: {file: 'CSCI5150_Few_Shot_Dynamics_Adaptation_v17.pptx', sha256: '0ce52e9d3efb86e5be7e835e02e1600c6bfafcea69a004dc28bd7aa714ad8fc8'},
  teammate: {file: 'CSCI5150_Few_Shot_Dynamics_Adaptation_v14(1).pptx', sha256: 'dbdac1cf51065437ffcdf47ded2cfb7dfd14c823c1e3b3b26216c03c6e2071f4'},
};
for (const record of Object.values(inputs)) {
  const bytes = await fs.readFile(path.join(root, 'presentation', record.file));
  if (createHash('sha256').update(bytes).digest('hex') !== record.sha256) throw new Error(`Review the changed input before merging: ${record.file}`);
}
if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const {FileBlob, PresentationFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const deck = await PresentationFile.importPptx(await FileBlob.load(path.join(root, 'presentation', inputs.current.file)));
const teammate = await PresentationFile.importPptx(await FileBlob.load(path.join(root, 'presentation', inputs.teammate.file)));
if (deck.slides.items.length !== 14 || teammate.slides.items.length !== 14) throw new Error('Expected fourteen slides in both branches.');
const previous = JSON.parse(await fs.readFile(path.join(root, 'presentation/speaker_notes_v17.json'), 'utf8')).slides;
const mergedPages = [5, 6, 7, 8];
for (const number of mergedPages) {
  const target = deck.slides.items[number - 1];
  const current = target.speakerNotes.text;
  const updated = teammate.slides.items[number - 1].speakerNotes.text;
  const marker = 'Delivery cue:';
  if (!current.includes(marker) || !updated.includes(marker)) throw new Error(`Missing narration boundary on slide ${number}`);
  const narration = updated.slice(0, updated.indexOf(marker)).trim();
  const retained = current.slice(current.indexOf(marker));
  target.speakerNotes.text = `${narration}\n\n${retained}`;
}

const build = path.join(root, '.local/pptx-v18');
await fs.mkdir(path.join(build, 'rendered'), {recursive: true});
await (await PresentationFile.exportPptx(deck)).save(path.join(build, 'candidate.pptx'));
for (let pass = 0; pass < 4; pass++) {
  for (let i = 0; i < deck.slides.items.length; i++) {
    const png = await deck.slides.items[i].export({format: 'png'});
    if (pass === 3) await fs.writeFile(path.join(build, 'rendered', `slide-${i + 1}.png`), new Uint8Array(await png.arrayBuffer()));
  }
}
const notes = deck.slides.items.map((slide, i) => ({number: i + 1, title: previous[i].title, notes: slide.speakerNotes.text}));
await fs.writeFile(path.join(root, 'presentation/speaker_notes_v18.json'), JSON.stringify({sources: inputs, slides: notes}, null, 2) + '\n');
const lines = ['# English presentation script, version 18', '',
  'This 14-slide draft introduces Cartpole and Reacher, state-based world models under physical change, and MAML on slides 2-4. Timing remains provisional.', '',
  'Complete notes and source attribution are preserved in `speaker_notes_v18.json` and the PowerPoint. Slides 8 and 11 contain the full result tables. The closing notes retain question preparation.', ''];
let words = 0;
for (const item of notes) {
  const narration = item.notes.split(/\n(?:Sources?:|# Questions and short answers)/)[0].trim();
  lines.push(`## Slide ${item.number}: ${item.title}`, '', narration, '');
  words += narration.split(/\n\nDelivery cue:|\nDelivery cue:/)[0].split(/\s+/).length;
}
await fs.writeFile(path.join(root, 'presentation/speaker_script_v18.md'), lines.join('\n'));
const manifest = {
  sources: inputs,
  slide_count: 14,
  merged_narration_slides: mergedPages,
  strategy: 'Keep every V17 visible slide. Replace only the spoken narration before Delivery cue on slides 5-8 with the teammate version. Preserve all V17 delivery cues, sources, detailed notes, page references, and Q&A material.',
  three_way_review: 'The teammate branch has no rendered slide changes relative to V14. Its substantive changes are shortened narration on slides 5-8. Additional empty shape text paragraphs and a table object name are save metadata without visible effect.',
  conflict_resolution: 'No overlapping substantive changes. The V17 opening, H100 definition, updated Reacher budget narration, conclusion narration, and page references remain current.',
  approximate_spoken_words: words,
};
await fs.writeFile(path.join(root, 'presentation/merge_v18_manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log(JSON.stringify({slides: notes.length, mergedNarrationSlides: mergedPages, approximateSpokenWords: words, candidate: path.join(build, 'candidate.pptx')}));
