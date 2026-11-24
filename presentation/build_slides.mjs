// Revise the connected deck using the measured CUHK template design.
// Input: { talk, data, root, from, to, qaText?, assetBytes? }; indexes are inclusive and zero-based.
// Figures are original published artwork, manuscript figures, or archived scientific exports.

const C = { purple: '#722C72', gold: '#C69422', teal: '#00828D', blue: '#016FBF', ink: '#171717', gray: '#555555' };
const FONT = 'Palatino Linotype';
const TOTAL = 14;
let embeddedAssets = {};

function text(s, value, x, y, w, h, size = 24, color = C.ink, bold = false) {
  const t = s.shapes.add({ geometry: 'textbox', name: value.slice(0, 65), position: { left: x, top: y, width: w, height: h }, fill: 'none', line: { fill: 'none', width: 0 } });
  t.text = value;
  t.text.style = { typeface: FONT, fontSize: size, color, bold };
  t.text.insets = 0;
  return t;
}

function image(s, root, path, x, y, w, h, alt, crop) {
  const source = embeddedAssets[path] ? { blob: embeddedAssets[path], contentType: 'image/png' } : { path: `${root}/${path}` };
  return s.images.add({ ...source, alt, fit: crop ? 'cover' : 'contain', position: { left: x, top: y, width: w, height: h }, ...(crop ? { crop } : {}) });
}

function header(s, root, title, n, source = '') {
  // Source template header geometry, original logo bytes, and original logo crop.
  s.shapes.add({ geometry: 'rect', name: 'CUHK purple title band', position: { left: 0, top: 0, width: 960, height: 50 }, fill: C.purple, line: { fill: C.purple, width: 0 } });
  s.shapes.add({ geometry: 'rect', name: 'CUHK gold accent', position: { left: 0, top: 0, width: 52.34, height: 50 }, fill: C.gold, line: { fill: C.gold, width: 0 } });
  image(s, root, 'presentation/template_assets/cuhk_logo.png', 897.41, 4.13, 58.17, 42.01, 'Original CUHK crest from the supplied template', { left: 0.22912, right: 0.24527, top: 0, bottom: 0.3047 });
  text(s, title, 63, 12, 825, 36, 26.67, '#FFFFFF');
  text(s, `${n}/${TOTAL}`, 882, 565, 58, 27, 15.56, C.purple);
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
  embeddedAssets = input.assetBytes || {};
  presentation.theme.defaultFont = FONT;
  for (let index = from; index <= to; index++) {
    const n = index + 1;
    const key = talk.slides[index]?.key || 'closing';
    const s = index < presentation.slides.items.length ? presentation.slides.getItem(index) : presentation.slides.add({ width: 960, height: 600 });
    // The requested restyle replaces owned slide content while retaining slide IDs.
    const old = JSON.parse(await (await s.export({ format: 'layout' })).text());
    const ids = old.elements.filter(e => e.editable !== false && e.kind !== 'tableCell').map(e => e.id);
    if (ids.length) presentation.delete(ids);
    s.size = { width: 960, height: 600 };
    s.background.fill = '#FFFFFF';
    if (key === 'cover') {
      image(s, root, 'presentation/template_assets/cover_background.png', -6.55, 0, 966.55, 602.01, 'Original cover artwork from the supplied CUHK template');
      text(s, 'Few-Shot Dynamics Adaptation\nfor State-Based World Models\nwith MAML', 117.87, 175, 790, 150, 37.33, C.purple);
      text(s, 'Zeqi Li, Shengnan Cai, and Zhaotan Lin', 141, 350, 710, 32, 21.33, C.blue);
      text(s, 'CSCI5150 Course Project\nMachine Learning Algorithms and Applications', 141, 399, 710, 65, 20, C.blue);
      text(s, 'The Chinese University of Hong Kong', 149, 488, 700, 34, 20, C.teal);
    } else if (key === 'world_model') {
      header(s, root, 'Can a world model adapt when the physics changes?', n, 'State-based dynamics component. World Models: Ha and Schmidhuber (2018).');
      text(s, 'State-based world models', 60, 79, 840, 35, 25, C.purple, true);
      text(s, 'Predict the next physical state from the current state and action.\nRepeated predictions generate a future trajectory.', 60, 119, 840, 65, 23);
      text(s, 'Why adaptation is needed', 60, 196, 840, 35, 25, C.purple, true);
      text(s, 'Changes in motor strength or damping alter the outcome of the\nsame action, making previously learned predictions inaccurate.', 60, 236, 840, 65, 23);
      text(s, 'Our setting', 60, 313, 840, 35, 25, C.purple, true);
      text(s, 'Cartpole: actuator gain and damping. Reacher: two joint gains.\nTask = fixed physical configuration. Sample = (state, action, next state).', 60, 353, 840, 65, 23);
      text(s, 'Research question', 60, 438, 840, 35, 25, C.purple, true);
      text(s, 'When does MAML improve prediction over pretraining + fine-tuning\nusing only 20 or 100 new transitions?', 60, 478, 840, 70, 23, C.purple);
    } else if (key === 'maml_intuition') {
      header(s, root, 'MAML: Model-Agnostic Meta-Learning', n, 'Original Figure 1: Finn, Abbeel, and Levine (2017), ICML. proceedings.mlr.press/v70/finn17a');
      image(s, root, 'presentation/figures/maml_figure1.png', 45, 105, 555, 307, 'Original MAML paper Figure 1: meta-learning an initialization that can adapt to different task optima');
      text(s, 'Inner loop', 625, 114, 280, 40, 26, C.teal, true);
      text(s, "Adapt a copy of the model\nusing a task's support\nexamples.", 625, 161, 285, 112, 23);
      text(s, 'Outer loop', 625, 292, 280, 40, 26, C.purple, true);
      text(s, 'Improve the shared\ninitialization using query\nerror after adaptation.', 625, 339, 285, 112, 23);
      text(s, 'θ: shared initialization. θ*: task-specific optima.\n∇L: gradients of the task losses.', 60, 429, 545, 59, 21);
      text(s, 'MAML optimizes prediction after adaptation.\nPretraining optimizes pooled prediction before adaptation.', 60, 500, 840, 58, 23, C.purple, true);
    } else if (key === 'protocol') {
      header(s, root, 'Paired evaluation on unseen dynamics', n, 'Same architecture and target data. Source-state normalization. Matched full source-draw budgets.');
      text(s, 'Methods', 60, 88, 165, 38, 25, C.purple, true);
      text(s, 'MAML vs. pooled pretraining + fine-tuning (FT).\nFrozen control: no updates on the target task.', 240, 85, 665, 68, 23);
      text(s, 'Target data', 60, 194, 165, 38, 25, C.purple, true);
      text(s, 'Support: K = 20 or 100 transitions for adaptation.\nQuery: separate episodes for evaluation.\n3 trained seeds × 3 independent trajectory collections.', 240, 191, 665, 100, 23);
      text(s, 'Selection', 60, 325, 165, 38, 25, C.purple, true);
      text(s, 'Train on source tasks. Select checkpoints and adaptation\nsettings on validation tasks. Evaluate on new test tasks.', 240, 322, 665, 70, 23);
      text(s, 'Metrics', 60, 431, 165, 38, 25, C.purple, true);
      text(s, 'NMSE: normalized mean squared error (lower is better).\nH100: state error at the 100th recursive prediction.\np95: 95th percentile of episode endpoint errors.', 240, 428, 665, 100, 23);
    } else if (key === 'sine') {
      header(s, root, 'Sine regression: few-shot adaptation', n, 'MSE = mean squared prediction error. Shading: ±1 standard deviation across 3 trained seeds.\nEqual source-label budgets. Learning rates selected on validation tasks.');
      text(s, 'Each task has its own amplitude A and phase φ: y = A sin(x − φ).\nK = 5, 10, or 20 labeled points per function. Test: 600 new functions.', 60, 76, 850, 64, 23);
      image(s, root, 'presentation/figures/sine_adaptation.png', 25, 143, 910, 330, 'Scientific adaptation curves at K=5, 10, and 20 with training-seed standard deviations');
      text(s, 'After 5 updates, MAML lowers MSE vs. pretraining + FT:', 60, 484, 850, 34, 23, C.purple, true);
      text(s, 'K=5: 74.8%       K=10: 86.8%       K=20: 93.1%', 60, 519, 850, 34, 25, C.purple, true);
    } else if (key === 'cartpole') {
      header(s, root, 'Cartpole: adaptation under matched source exposure', n, 'Error bars: standard deviation across 3 trained seeds after averaging 3 trajectory collections.');
      text(s, 'K=100 target transitions. Both methods: 984,000 full source draws/seed.', 60, 71, 850, 32, 22);
      text(s, 'Single / Combination: one / two parameters change within source ranges.\nOut of range: at least one parameter exceeds its source range.', 60, 106, 850, 51, 20.5);
      image(s, root, 'presentation/figures/cartpole_fairness.png', 25, 155, 910, 320, 'Scientific mean and p95 comparisons for Cartpole K=100 under matched source draws');
      text(s, 'Combination tasks: MAML lowers H100 mean by 24.85%\nand p95 by 8.79% vs. matched pretraining + fine-tuning.', 60, 477, 855, 59, 23, C.purple, true);
      text(s, 'K=20 favors fine-tuning. K=100 out-of-range p95 is higher with MAML.', 60, 536, 855, 25, 18, C.gray);
    } else if (key === 'reacher_budget') {
      header(s, root, 'Reacher: training budget and checkpoint selection', n, 'Original manuscript Figure 1. Each budget selects its best validation checkpoint.\nValidation curves precede retuning. Test range spans 3 task groups × 2 support budgets.');
      text(s, 'Budgets per method: 300 vs. 1,500 updates. Same data, model and loss.', 60, 72, 850, 31, 22);
      text(s, 'Dotted line: 300-update limit. Dots: best validation checkpoints.', 60, 107, 850, 29, 21);
      image(s, root, 'paper/figures/training_budget.png', 32, 137, 896, 359, 'Original manuscript validation curves for all three MAML and pretraining seeds');
      text(s, 'Fresh test: extended-budget MAML lowers H100 mean\nby 47.4–66.2% vs. its own 300-update-budget models.', 60, 503, 850, 57, 23, C.purple, true);
    } else if (key === 'reacher_rollouts') {
      header(s, root, 'Reacher: adaptation and recursive prediction', n, 'Original manuscript Figure 2. K = target transition labels. Curves average 3 seeds × 3 collections.');
      text(s, 'Out-of-range tasks. Models selected within a 1,500-update source budget.', 60, 70, 850, 32, 22);
      text(s, 'Frozen = no target updates. Pooled adapted = pretraining + fine-tuning.', 60, 104, 850, 30, 21);
      image(s, root, 'paper/figures/reacher_rollouts.png', 32, 137, 896, 365, 'Original manuscript rollout curves at K=20 and K=100 for frozen and adapted predictors');
      text(s, 'K=20: fine-tuning has lower H100 mean.\nK=100: MAML 0.269 vs. fine-tuning 0.301 (10.68% lower).', 60, 505, 855, 54, 23, C.purple, true);
    } else if (key === 'local_global') {
      header(s, root, 'Local accuracy and rollout quality can disagree', n, 'Means over 3 trained seeds and 3 trajectory collections. Percentages use unrounded errors.\nSource: archived Reacher test summary.');
      const r = data.reacher.find(r => r.arm === 'updates1500' && r.group === 'ood' && r.k === 20);
      text(s, 'Reacher, out-of-range tasks, K=20 target transitions.\nModels selected within a 1,500-update source budget.', 60, 75, 850, 60, 22);
      text(s, 'One step: input the true state. Rollout: reuse predicted states.\nNMSE = normalized mean squared error; lower is better.', 60, 150, 850, 60, 22);
      table(s, [['Metric', 'MAML', 'Fine-tuning', 'MAML vs. fine-tuning'], ['One-step NMSE', r.maml.teacher_nmse.mean.toFixed(4), r.finetune.teacher_nmse.mean.toFixed(4), '22.13% lower'], ['Step-100 NMSE', r.maml.h100_nmse.mean.toFixed(4), r.finetune.h100_nmse.mean.toFixed(4), '49.40% higher']], 60, 232, [228, 165, 175, 272], 192, 21);
      text(s, 'Evaluate adaptation at the intended prediction horizon.', 60, 468, 840, 74, 28, C.purple, true);
    } else if (key === 'conclusion') {
      header(s, root, 'When MAML helps world-model prediction', n, 'Evidence: observed-state dynamics in Cartpole and Reacher.\nH100 = step-100 normalized state error.');
      text(s, 'Sine regression confirms useful few-shot adaptation\nin our implementation.', 60, 80, 840, 67, 27, C.purple, true);
      text(s, 'Dynamics: H100 mean vs. pretraining + fine-tuning.\nK=100 target transitions.', 60, 172, 840, 58, 23);
      text(s, 'Cartpole combination tasks: 24.85% lower error\nwith matched source draws.', 60, 248, 840, 65, 24);
      text(s, 'Reacher out-of-range tasks: 10.68% lower error\nwith a 1,500-update source budget.', 60, 328, 840, 65, 24);
      text(s, 'At K=20, fine-tuning leads in the final dynamics comparisons.', 60, 416, 840, 32, 22);
      text(s, 'Support size, source training, and prediction horizon\nshape the benefit of adaptation.', 60, 478, 840, 66, 26, C.teal);
    } else if (key === 'closing') {
      const closingLines = [
        ['Thank you', 225, 70, 48, '#4472C4'],
        ['Questions', 318, 45, 29, C.teal],
        ['Zeqi Li, Shengnan Cai, and Zhaotan Lin', 430, 42, 22, C.purple],
        ['github.com/ArthasL1/adaptive-world-models', 485, 40, 21, C.blue, 'https://github.com/ArthasL1/adaptive-world-models'],
      ];
      for (const [value, y, h, size, color, uri] of closingLines) {
        const line = text(s, value, 90, y, 780, h, size, color);
        line.text.style = { typeface: FONT, fontSize: size, color, alignment: 'center' };
        if (uri) line.hyperlink = { uri, isExternal: true };
      }
      text(s, `${n}/${TOTAL}`, 882, 565, 58, 27, 15.56, C.purple);
      s.speakerNotes.text = `${talk.closing.script}\n\nDelivery cue: ${talk.closing.cue}\n\n` + (input.qaText || 'See presentation/qa_notes.md.');
    } else if (key === 'cartpole_full' || key === 'reacher_full') {
      const cp = key === 'cartpole_full';
      header(s, root, cp ? 'Cartpole: complete final comparisons' : 'Reacher: final results (1,500-update budget)', n,
        'Entries: mean ± standard deviation over 3 trained seeds, after averaging 3 collections.\np95 is calculated within each seed/group/collection, then averaged.');
      text(s, 'Step-100 normalized MSE (lower is better). K = target support labels.\nFT = pretraining + fine-tuning. p95 = 95th-percentile episode error.', 60, 70, 850, 56, 21);
      const rows = cp ? data.cartpole : data.reacher.filter(r => r.arm === 'updates1500');
      const ft = cp ? 'pooled164' : 'finetune';
      const full = table(s, [['K / group', 'MAML mean', 'FT mean', 'MAML p95', 'FT p95'], ...rows.map(r => [`${r.k} / ${groupName(r.group)}`, summary(r, 'maml', 'h100_nmse'), summary(r, ft, 'h100_nmse'), summary(r, 'maml', 'h100_p95'), summary(r, ft, 'h100_p95')])], 30, 134, [220, 170, 170, 170, 170], 360, 18);
      full.cells.block({ row: cp ? 5 : 6, column: 0, rowCount: 1, columnCount: 5 }).assign({ fill: '#F4EAF4' });
      full.cells.block({ row: cp ? 5 : 6, column: 1, rowCount: 1, columnCount: 1 }).assign({ textStyle: { bold: true, color: C.purple } });
      if (cp) text(s, 'At K=100, combination tasks favor MAML on mean and p95.', 60, 510, 850, 35, 23, C.teal);
      else {
        text(s, "MAML's mean advantage is on out-of-range tasks at K=100.", 60, 502, 850, 33, 23, C.teal);
        text(s, 'p95 is 2.49% lower on average, with mixed seed/collection agreement.', 60, 535, 850, 24, 18);
      }
    } else if (key === 'context') {
      header(s, root, 'Research foundations and contribution', n, 'Scope: observed-state dynamics and recorded-action rollouts in two simulators.\nPaired target data, source-exposure controls, and mean/tail evaluation.');
      const foundations = table(s, [['Research foundation', 'Connection to this project'], ['MAML · Finn et al. (2017)', 'Initialization optimized for adaptation'], ['Learning to Adapt\nNagabandi et al. (2019)', 'Meta-learning for dynamics adaptation'], ['World Models · Ha and\nSchmidhuber (2018)', 'Learned dynamics for imagined trajectories'], ['DeepMind Control Suite\nTassa et al. (2018)', 'Physical benchmarks for our task families']], 60, 80, [390, 450], 320, 21);
      foundations.cells.block({ row: 0, column: 0, rowCount: 5, columnCount: 2 }).assign({ margins: { left: 10, right: 7, top: 6, bottom: 6 } });
      const papers = [
        [1, 'MAML', 'https://proceedings.mlr.press/v70/finn17a.html'],
        [2, 'Learning to Adapt', 'https://arxiv.org/abs/1803.11347'],
        [3, 'World Models', 'https://arxiv.org/abs/1803.10122'],
        [4, 'DeepMind Control Suite', 'https://arxiv.org/abs/1801.00690'],
      ];
      for (const [row, title, uri] of papers) {
        const label = foundations.getCell(row, 0).text.get(title);
        label.link = { uri, isExternal: true };
      }
      text(s, 'Our study: sine regression, Cartpole, and Reacher\nwith a shared MAML implementation.', 60, 419, 840, 60, 24, C.purple, true);
      text(s, 'We measure how source training budget, support size,\nand prediction horizon affect adaptation.', 60, 490, 840, 60, 23);
    }
    if (key !== 'closing') {
      const t = talk.slides[index];
      s.speakerNotes.text = `${t.script}\n\nDelivery cue: ${t.cue}\n\nSources:\n${t.sources.join('\n')}${t.note ? '\n\n'+t.note : ''}`;
    }
  }
  return { slideCount: presentation.slides.items.length, updated: [from + 1, to + 1], canvas: [960, 600] };
}
