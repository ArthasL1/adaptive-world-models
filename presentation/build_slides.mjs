// Revise the connected deck using the measured CUHK template design.
// Input: { talk, data, root, from, to, qaText? }; indexes are inclusive and zero-based.
// Figures are manuscript originals or scientific exports of archived experiment data.

const C = { purple: '#722C72', gold: '#C69422', teal: '#00828D', blue: '#016FBF', ink: '#171717', gray: '#555555' };
const FONT = 'Palatino Linotype';

function text(s, value, x, y, w, h, size = 24, color = C.ink, bold = false) {
  const t = s.shapes.add({ geometry: 'textbox', name: value.slice(0, 65), position: { left: x, top: y, width: w, height: h }, fill: 'none', line: { fill: 'none', width: 0 } });
  t.text = value;
  t.text.style = { typeface: FONT, fontSize: size, color, bold };
  t.text.insets = 0;
  return t;
}

function image(s, root, path, x, y, w, h, alt, crop) {
  return s.images.add({ path: `${root}/${path}`, alt, fit: crop ? 'cover' : 'contain', position: { left: x, top: y, width: w, height: h }, ...(crop ? { crop } : {}) });
}

function header(s, root, title, n, source = '') {
  // Source template header geometry, original logo bytes, and original logo crop.
  s.shapes.add({ geometry: 'rect', name: 'CUHK purple title band', position: { left: 0, top: 0, width: 960, height: 50 }, fill: C.purple, line: { fill: C.purple, width: 0 } });
  s.shapes.add({ geometry: 'rect', name: 'CUHK gold accent', position: { left: 0, top: 0, width: 52.34, height: 50 }, fill: C.gold, line: { fill: C.gold, width: 0 } });
  image(s, root, 'presentation/template_assets/cuhk_logo.png', 897.41, 4.13, 58.17, 42.01, 'Original CUHK crest from the supplied template', { left: 0.22912, right: 0.24527, top: 0, bottom: 0.3047 });
  text(s, title, 63, 12, 825, 36, 26.67, '#FFFFFF');
  text(s, `${n}/14`, 882, 565, 58, 27, 15.56, C.purple);
  if (source) text(s, source, 58, 558, 804, 38, 14, C.gray);
}

function table(s, values, x, y, widths, height, size = 21) {
  const t = s.tables.add({ rows: values.length, columns: widths.length, left: x, top: y, width: widths.reduce((a, b) => a + b, 0), height, columnWidths: widths, values });
  t.borders.assign({ fill: '#DED8DE', width: 1, style: 'solid' });
  t.cells.block({ row: 0, column: 0, rowCount: values.length, columnCount: widths.length }).assign({ fill: '#FFFFFF', textStyle: { typeface: FONT, fontSize: size, color: C.ink }, margins: { left: 10, right: 7, top: 9, bottom: 9 } });
  t.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: widths.length }).assign({ fill: C.purple, textStyle: { typeface: FONT, fontSize: size, color: '#FFFFFF', bold: true } });
  return t;
}

const summary = (r, m, metric) => `${r[m][metric].mean.toFixed(3)} ± ${r[m][metric].sd.toFixed(3)}`;
const groupName = key => ({ single: 'Single', composition: 'Combination', ood: 'Out of range' })[key];

export async function buildSlides({ presentation, input }) {
  const { talk, data, root, from, to } = input;
  presentation.theme.defaultFont = FONT;
  for (let index = from; index <= to; index++) {
    const n = index + 1;
    const s = index < presentation.slides.items.length ? presentation.slides.getItem(index) : presentation.slides.add({ width: 960, height: 600 });
    // The requested restyle replaces owned slide content while retaining slide IDs.
    const old = JSON.parse(await (await s.export({ format: 'layout' })).text());
    const ids = old.elements.filter(e => e.editable !== false && e.kind !== 'tableCell').map(e => e.id);
    if (ids.length) presentation.delete(ids);
    s.size = { width: 960, height: 600 };
    s.background.fill = '#FFFFFF';
    if (n === 1) {
      image(s, root, 'presentation/template_assets/cover_background.png', -6.55, 0, 966.55, 602.01, 'Original cover artwork from the supplied CUHK template');
      text(s, 'Few-Shot Dynamics Adaptation\nfor State-Based World Models\nwith MAML', 117.87, 175, 790, 150, 37.33, C.purple);
      text(s, 'Zeqi Li, Shengnan Cai, and Zhaotan Lin', 141, 350, 710, 32, 21.33, C.blue);
      text(s, 'CSCI5150 Course Project\nMachine Learning Algorithms and Applications', 141, 399, 710, 65, 20, C.blue);
      text(s, 'The Chinese University of Hong Kong', 149, 488, 700, 34, 20, C.teal);
    } else if (n === 2) {
      header(s, root, 'World-model adaptation under physical change', n, 'World Models: Ha and Schmidhuber (2018). Environments: DeepMind Control Suite.');
      text(s, 'Can a few new transitions restore useful predictions\nwhen the physical environment changes?', 65, 112, 835, 88, 28, C.purple, true);
      text(s, 'Next state = f(current state, action)', 65, 247, 830, 55, 32, C.teal);
      text(s, 'Each predicted state becomes an input to the next prediction.', 65, 318, 825, 65, 24);
      text(s, 'Cartpole', 65, 425, 380, 38, 25, C.purple, true);
      text(s, 'Actuator gain and damping', 65, 472, 400, 55, 23);
      text(s, 'Reacher', 535, 425, 380, 38, 25, C.purple, true);
      text(s, 'Shoulder and wrist actuator gains', 535, 472, 380, 65, 23);
    } else if (n === 3) {
      header(s, root, 'Learning an initialization for adaptation', n, 'Finn et al. (2017), MAML. Nagabandi et al. (2019), meta-learned dynamics adaptation.');
      text(s, 'MAML', 65, 115, 385, 40, 28, C.purple, true);
      text(s, 'Inner updates fit support data.\nThe outer objective evaluates\nquery predictions after adaptation.', 65, 170, 395, 140, 23);
      text(s, 'Ordinary pretraining', 535, 115, 370, 40, 28, C.purple, true);
      text(s, 'Training fits pooled source data.\nTest-time fine-tuning uses the\nsame target support samples.', 535, 170, 370, 140, 23);
      text(s, 'Inner update:  θ′ = θ − α ∇θ Lsupport(θ)', 65, 350, 840, 55, 29, C.teal);
      text(s, 'Exact second-order MAML. Same residual network: 2 layers, 64 units.', 65, 427, 830, 60, 22);
      text(s, 'Frozen controls quantify the contribution of adaptation.', 65, 493, 840, 42, 24, C.purple);
    } else if (n === 4) {
      header(s, root, 'Paired evaluation on unseen dynamics', n, 'K counts adaptation labels. The candidate support pool contains 400 transitions.');
      table(s, [['Stage', 'Purpose'], ['Source tasks', 'Train the initialization'], ['Validation tasks', 'Select checkpoints and adaptation settings'], ['New test tasks', 'Evaluate fixed choices on fresh trajectories']], 60, 114, [225, 615], 245, 23);
      text(s, '3 trained seeds × 3 independent trajectory collections', 65, 393, 830, 45, 25, C.teal);
      text(s, 'K = 20 / 100. Identical supports and queries across methods.', 65, 451, 835, 45, 23);
      text(s, 'One-step error, step-100 endpoint error, and p95', 65, 505, 835, 40, 23);
    } else if (n === 5) {
      header(s, root, 'Sine regression: few-shot adaptation', n, 'Archived sine experiment. Shading: ±1 training-seed SD. Validation-selected learning rates.');
      text(s, '600 held-out functions. Equal source-label budgets.', 60, 82, 850, 40, 24);
      image(s, root, 'presentation/figures/sine_adaptation.png', 25, 130, 910, 340, 'Scientific adaptation curves at K=5, 10, and 20 with training-seed standard deviations');
      text(s, '74.8–93.1% lower test MSE after five updates', 60, 490, 850, 42, 27, C.purple, true);
    } else if (n === 6) {
      header(s, root, 'Cartpole: adaptation under matched source exposure', n, 'K=100. Error bars: training-seed SD after collection averaging. Full source draws: 984,000/seed.');
      text(s, 'The final comparison covers every task group.', 60, 82, 850, 40, 24);
      image(s, root, 'presentation/figures/cartpole_fairness.png', 25, 130, 910, 340, 'Scientific mean and p95 comparisons for Cartpole K=100 under matched source draws');
      text(s, 'Combination tasks: 24.85% lower mean and 8.79% lower p95', 60, 490, 855, 36, 25, C.purple, true);
      text(s, 'K=20 favors fine-tuning. Tail improvements depend on the task group.', 60, 530, 855, 27, 20, C.gray);
    } else if (n === 7) {
      header(s, root, 'Reacher: training budget and checkpoint selection', n, 'Original manuscript Figure 1. Curves show the inherited validation criterion, before adaptation retuning.');
      text(s, 'Both methods: 300 to 1,500 available source updates', 60, 80, 850, 42, 24);
      image(s, root, 'paper/figures/training_budget.png', 32, 137, 896, 359, 'Original manuscript validation curves for all three MAML and pretraining seeds');
      text(s, 'Fresh test: 47.4–66.2% lower MAML H100 mean vs. 300 updates', 60, 514, 850, 38, 23, C.purple, true);
    } else if (n === 8) {
      header(s, root, 'Reacher: adaptation and recursive prediction', n, 'Original manuscript Figure 2. Curves average 3 seeds and 3 independent trajectory collections.');
      text(s, 'Extended-budget models on out-of-range physical tasks', 60, 80, 850, 42, 24);
      image(s, root, 'paper/figures/reacher_rollouts.png', 32, 137, 896, 365, 'Original manuscript rollout curves at K=20 and K=100 for frozen and adapted predictors');
      text(s, 'K=100: MAML improves H100 mean by 10.68% over fine-tuning.', 60, 514, 855, 38, 24, C.purple, true);
    } else if (n === 9) {
      header(s, root, 'Local accuracy and rollout quality can disagree', n, 'Reacher extended budget, out-of-range tasks, K=20. Values from the archived test summary.');
      const r = data.reacher.find(r => r.arm === 'updates1500' && r.group === 'ood' && r.k === 20);
      text(s, 'One-step predictions use true states. Rollouts use predicted states.', 60, 107, 850, 70, 24);
      table(s, [['Metric', 'MAML', 'Fine-tuning', 'MAML change'], ['One-step NMSE', r.maml.teacher_nmse.mean.toFixed(6), r.finetune.teacher_nmse.mean.toFixed(6), '22.13% lower'], ['Step-100 NMSE', r.maml.h100_nmse.mean.toFixed(6), r.finetune.h100_nmse.mean.toFixed(6), '49.40% higher']], 60, 211, [240, 180, 180, 240], 192, 21);
      text(s, 'Recursive evaluation captures behavior\nthat local accuracy misses.', 65, 449, 835, 90, 28, C.purple, true);
    } else if (n === 10) {
      header(s, root, 'When MAML helps world-model prediction', n, 'Evidence scope: observed-state dynamics in two simulators. Control returns need separate evaluation.');
      text(s, 'MAML learns useful few-shot adaptation', 65, 116, 840, 55, 30, C.purple, true);
      text(s, 'Cartpole: 24.85% lower combination-task mean at K=100', 65, 218, 830, 55, 24);
      text(s, 'Reacher: 10.68% lower out-of-range mean at K=100', 65, 295, 830, 55, 24);
      text(s, 'Ordinary fine-tuning remains stronger at K=20.', 65, 372, 830, 55, 24);
      text(s, 'Support size, source training, and prediction horizon\nshape the value of adaptation.', 65, 464, 830, 83, 27, C.teal);
    } else if (n === 11) {
      text(s, 'Thank you', 345, 225, 390, 70, 48, '#4472C4');
      text(s, 'Questions', 405, 318, 270, 45, 29, C.teal);
      text(s, 'Zeqi Li, Shengnan Cai, and Zhaotan Lin', 245, 430, 650, 42, 22, C.purple);
      text(s, 'github.com/ArthasL1/adaptive-world-models', 245, 485, 650, 40, 21, C.blue);
      text(s, '11/14', 882, 565, 58, 27, 15.56, C.purple);
      s.speakerNotes.text = '9:00-10:00. Keep each answer to about 20-30 seconds.\n\n' + (input.qaText || 'See presentation/qa_notes.md.');
    } else if (n === 12 || n === 13) {
      const cp = n === 12;
      header(s, root, `${cp ? 'Cartpole' : 'Reacher'}: complete final comparisons`, n, 'Mean ± SD over 3 trained seeds after collection averaging. H100 is the step-100 endpoint error.');
      const rows = cp ? data.cartpole : data.reacher.filter(r => r.arm === 'updates1500');
      const ft = cp ? 'pooled164' : 'finetune';
      table(s, [['K / group', 'MAML mean', 'FT mean', 'MAML p95', 'FT p95'], ...rows.map(r => [`${r.k} / ${groupName(r.group)}`, summary(r, 'maml', 'h100_nmse'), summary(r, ft, 'h100_nmse'), summary(r, 'maml', 'h100_p95'), summary(r, ft, 'h100_p95')])], 30, 134, [220, 170, 170, 170, 170], 360, 18);
      text(s, cp ? 'Matched full source-draw budgets.' : 'Extended training budget for both methods.', 60, 510, 850, 35, 23, C.teal);
      s.speakerNotes.text = `Backup evidence: ${cp ? 'Cartpole fairness' : 'Reacher budget'} final test summary. p95 is calculated within group/seed/collection cells, then averaged. The three training seeds are the independent trained models.`;
    } else if (n === 14) {
      header(s, root, 'Research context and evaluation scope', n);
      text(s, 'Research foundations', 65, 105, 830, 45, 28, C.purple, true);
      text(s, 'Finn et al. (2017): Model-Agnostic Meta-Learning\nNagabandi et al. (2019): meta-learned dynamics adaptation\nTassa et al. (2018): DeepMind Control Suite\nHa and Schmidhuber (2018): World Models', 65, 166, 835, 170, 23);
      text(s, 'Scope of the evidence', 65, 366, 830, 45, 28, C.purple, true);
      text(s, 'Observed states, fixed task parameters, recursive prediction.\nFull source draws match. Selected iterations and compute can differ.\nPerception, planning, and control returns need separate evaluation.', 65, 430, 835, 120, 21);
      s.speakerNotes.text = 'References: Finn et al. (2017), https://proceedings.mlr.press/v70/finn17a.html. Nagabandi et al. (2019), https://arxiv.org/abs/1803.11347. Tassa et al. (2018), https://arxiv.org/abs/1801.00690. Ha and Schmidhuber (2018), https://arxiv.org/abs/1803.10122. Complete bibliography: paper/references.bib. AI assistance supported code, experiments, literature retrieval, and manuscript/presentation preparation. The team should review the claims and course disclosure requirements.';
    }
    if (n <= 10) {
      const t = talk.slides[index];
      s.speakerNotes.text = `${t.window} (${t.seconds} seconds)\n\n${t.script}\n\nDelivery cue: ${t.cue}\n\nSources:\n${t.sources.join('\n')}`;
    }
  }
  return { slideCount: presentation.slides.items.length, updated: [from + 1, to + 1], canvas: [960, 600] };
}
