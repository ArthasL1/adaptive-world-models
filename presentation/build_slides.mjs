// Revise the connected deck using the measured CUHK template design.
// Input: { talk, data, root, from, to, qaText?, assetBytes? }; indexes are inclusive and zero-based.
// Figures are manuscript originals or scientific exports of archived experiment data.

const C = { purple: '#722C72', gold: '#C69422', teal: '#00828D', blue: '#016FBF', ink: '#171717', gray: '#555555' };
const FONT = 'Palatino Linotype';
const TOTAL = 19;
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

// Editable explanatory diagrams. The rectangles and arrows represent model/data flow.
function node(s, label, x, y, w, h, color = C.purple, size = 23) {
  const box = s.shapes.add({ geometry: 'rect', name: label, position: { left: x, top: y, width: w, height: h }, fill: '#FFFFFF', line: { fill: color, width: 1.6 } });
  box.text = label;
  box.text.style = { typeface: FONT, fontSize: size, color, alignment: 'center', verticalAlignment: 'middle' };
  box.text.insets = { left: 7, right: 7, top: 9, bottom: 7 };
  return box;
}

function arrow(s, x, y, w = 55, color = C.gray) {
  return s.shapes.add({ geometry: 'rightArrow', name: 'Data flow', position: { left: x, top: y, width: w, height: 17 }, fill: color, line: { fill: color, width: 0 } });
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
      header(s, root, 'World-model prediction under physical change', n, 'State-based dynamics component. World Models: Ha and Schmidhuber (2018).');
      text(s, 'A learned model predicts what happens after an action.', 60, 98, 845, 70, 28, C.purple, true);
      node(s, 'Observed state\n+ action', 60, 227, 215, 86, C.teal);
      arrow(s, 291, 260, 58);
      node(s, 'Neural dynamics\nmodel', 365, 227, 235, 86);
      arrow(s, 616, 260, 58);
      node(s, 'Predicted\nnext state', 690, 227, 210, 86, C.teal);
      text(s, 'Feed predictions back to imagine a longer trajectory.', 60, 350, 840, 50, 24);
      text(s, 'Changed motor strength or damping changes the dynamics.', 60, 419, 840, 50, 23);
      text(s, 'Can a few new transitions restore useful predictions?', 60, 490, 840, 58, 27, C.purple, true);
    } else if (key === 'tasks') {
      header(s, root, 'What is a task, and what is a sample?', n, 'Physical parameters remain fixed within each task. They are never provided to the learner.');
      text(s, 'One task = one physical configuration', 60, 92, 840, 50, 29, C.purple, true);
      text(s, 'Cartpole', 60, 174, 400, 35, 26, C.teal, true);
      text(s, 'Actuator gain and joint damping', 60, 219, 410, 62, 23);
      text(s, 'Reacher', 520, 174, 380, 35, 26, C.teal, true);
      text(s, 'Shoulder and wrist actuator gains', 520, 219, 380, 62, 23);
      table(s, [['Test group', 'Physical change'], ['Single-factor', 'One parameter changes within its source range'], ['Combination', 'Both parameters change within their source ranges'], ['Out of range', 'At least one parameter exceeds its source range']], 60, 300, [225, 615], 200, 21);
      text(s, 'One labeled sample = (state, action, next state)', 60, 515, 840, 40, 25, C.purple);
    } else if (key === 'maml_intuition') {
      header(s, root, 'MAML: learning a starting point that adapts', n, 'Finn, Abbeel, and Levine (2017), Model-Agnostic Meta-Learning.');
      text(s, 'Model-Agnostic Meta-Learning', 60, 93, 840, 45, 30, C.purple, true);
      text(s, 'Learn initial parameters that improve quickly with new data.', 60, 151, 840, 75, 27);
      text(s, 'Ordinary pretraining', 60, 274, 400, 42, 27, C.teal, true);
      text(s, 'Optimize prediction\non pooled source examples.', 60, 332, 395, 90, 25);
      text(s, 'MAML', 520, 274, 380, 42, 27, C.purple, true);
      text(s, 'Optimize prediction after\na few task-specific updates.', 520, 332, 380, 90, 25);
      text(s, 'Few-shot learning uses few target labels after learning\nfrom many source tasks.', 60, 468, 840, 82, 25, C.purple);
    } else if (key === 'maml_training') {
      header(s, root, 'How MAML trains across tasks', n, 'Schematic meta-training batch. Query losses update the shared initialization through adaptation.');
      text(s, 'θ denotes the shared initial model parameters.', 60, 64, 840, 30, 20, C.gray);
      text(s, 'Same starting point', 60, 100, 245, 42, 24, C.purple, true);
      text(s, 'Inner loop: support', 363, 100, 250, 42, 24, C.teal, true);
      text(s, 'Evaluate queries', 684, 100, 230, 42, 24, C.purple, true);
      ['A', 'B', 'C'].forEach((label, i) => {
        const y = 172 + i * 91;
        node(s, `Task ${label}: copy θ`, 60, y, 232, 60, C.purple, 24);
        arrow(s, 307, y + 21, 42);
        node(s, `Adapted model ${label}`, 365, y, 235, 60, C.teal, 23);
        arrow(s, 616, y + 21, 45);
        node(s, `Query loss ${label}`, 679, y, 221, 60, C.purple, 23);
      });
      text(s, 'Outer loop: improve θ using the average query loss', 60, 459, 840, 50, 28, C.purple, true);
      text(s, 'Repeat across tasks so the next starting point adapts better.', 60, 515, 840, 40, 23);
    } else if (key === 'adaptation') {
      header(s, root, 'Adaptation in a new environment', n, 'Both dynamics models: residual MLP, two 64-unit tanh layers. Adaptation settings are validation-selected.');
      text(s, 'Support: K labels for updates. Query: other episodes for evaluation.', 60, 95, 840, 70, 26, C.purple, true);
      node(s, 'MAML\ninitialization', 60, 207, 215, 82, C.purple, 24);
      arrow(s, 291, 238, 58);
      node(s, 'Adapt on K\nsupport labels', 365, 207, 235, 82, C.teal, 24);
      arrow(s, 616, 238, 58);
      node(s, 'Predict query\ntrajectories', 690, 207, 210, 82, C.purple, 23);
      node(s, 'Pretrained\ninitialization', 60, 324, 215, 82, C.purple, 24);
      arrow(s, 291, 355, 58);
      node(s, 'Fine-tune on\nthe same labels', 365, 324, 235, 82, C.teal, 24);
      arrow(s, 616, 355, 58);
      node(s, 'Predict the same\ntrajectories', 690, 324, 210, 82, C.purple, 23);
      text(s, 'Adaptation gain: compare each model with its frozen control.', 60, 454, 840, 45, 23);
      text(s, 'Competitive gain: compare adapted MAML with fine-tuning.', 60, 505, 840, 45, 23, C.purple);
    } else if (key === 'protocol') {
      header(s, root, 'Paired evaluation on unseen dynamics', n, 'K counts adaptation labels from a 400-transition pool. Each dynamics domain has 10,800 source transitions.');
      table(s, [['Stage', 'Purpose'], ['Source tasks', 'Train the initialization'], ['Validation tasks', 'Select checkpoints and adaptation settings'], ['New test tasks', 'Evaluate fixed choices on fresh trajectories']], 60, 114, [225, 615], 245, 23);
      text(s, '3 trained seeds × 3 independent trajectory collections', 65, 393, 830, 45, 25, C.teal);
      text(s, 'K = 20 / 100. Identical supports and queries across methods.', 65, 451, 835, 45, 23);
      text(s, 'Matched full source draws. Source-only normalization.', 65, 505, 835, 40, 23);
    } else if (key === 'metrics') {
      header(s, root, 'One-step accuracy and recursive prediction', n, 'All errors use source-state scales. The recorded action sequence is supplied in both evaluations.');
      text(s, 'One-step: start from the true state at every prediction', 60, 93, 840, 50, 26, C.purple, true);
      node(s, 'True state', 60, 170, 210, 57, C.teal);
      arrow(s, 289, 190, 60);
      node(s, 'Model + action', 365, 170, 235, 57);
      arrow(s, 617, 190, 58);
      node(s, 'Next-state prediction', 692, 170, 208, 57, C.teal, 20);
      text(s, 'Recursive: use predicted states as later inputs', 60, 274, 840, 50, 26, C.purple, true);
      node(s, 'True initial\nstate', 60, 350, 150, 74, C.teal, 21);
      arrow(s, 224, 377, 31);
      node(s, 'Model\n+ action', 270, 350, 140, 74, C.purple, 21);
      arrow(s, 423, 377, 31);
      node(s, 'Predicted\nstate', 468, 350, 145, 74, C.teal, 21);
      arrow(s, 627, 377, 31);
      node(s, 'Model\n+ action', 673, 350, 140, 74, C.purple, 21);
      arrow(s, 827, 377, 31);
      text(s, '…', 869, 358, 50, 50, 32, C.teal);
      text(s, 'H100 = normalized error at the hundredth predicted state', 60, 471, 840, 42, 24, C.purple);
      text(s, 'Mean: average endpoint error.  p95: upper tail of episode errors.', 60, 520, 840, 35, 22);
    } else if (key === 'evidence') {
      header(s, root, 'The experimental evidence sequence', n, 'Completed studies using the shared differentiable adaptation core.');
      table(s, [['Study', 'Question', 'Key control'], ['Sine regression', 'Can our implementation\nlearn few-shot adaptation?', 'Matched source\nlabel counts'], ['Cartpole', 'Do gains survive matched\nsource-sample exposure?', '984,000 draws\nper method / seed'], ['Reacher', 'Does source-training\nbudget explain performance?', '300 vs. 1,500\navailable updates']], 60, 124, [210, 380, 250], 320, 22);
      text(s, 'From a positive control to physical prediction', 60, 475, 840, 50, 28, C.purple, true);
    } else if (key === 'sine') {
      header(s, root, 'Sine regression: few-shot adaptation', n, 'Archived sine experiment. Shading: ±1 training-seed SD. Validation-selected learning rates.');
      text(s, 'y = A sin(x − φ). 600 new functions. Equal source-label budgets.', 60, 82, 850, 40, 24);
      image(s, root, 'presentation/figures/sine_adaptation.png', 25, 130, 910, 340, 'Scientific adaptation curves at K=5, 10, and 20 with training-seed standard deviations');
      text(s, 'After 5 updates: 74.8–93.1% lower MSE than fine-tuning', 60, 490, 850, 42, 25, C.purple, true);
    } else if (key === 'cartpole') {
      header(s, root, 'Cartpole: adaptation under matched source exposure', n, 'K=100. Error bars: training-seed SD after collection averaging. Full source draws: 984,000/seed.');
      text(s, 'The final comparison covers every task group.', 60, 82, 850, 40, 24);
      image(s, root, 'presentation/figures/cartpole_fairness.png', 25, 130, 910, 340, 'Scientific mean and p95 comparisons for Cartpole K=100 under matched source draws');
      text(s, 'Combination tasks: 24.85% lower mean and 8.79% lower p95', 60, 490, 855, 36, 25, C.purple, true);
      text(s, 'K=20 favors fine-tuning. Tail improvements depend on the task group.', 60, 530, 855, 27, 20, C.gray);
    } else if (key === 'reacher_budget') {
      header(s, root, 'Reacher: training budget and checkpoint selection', n, 'Original manuscript Figure 1. Curves show the inherited validation criterion, before adaptation retuning.');
      text(s, 'Both methods: 300 to 1,500 available source updates', 60, 80, 850, 42, 24);
      image(s, root, 'paper/figures/training_budget.png', 32, 137, 896, 359, 'Original manuscript validation curves for all three MAML and pretraining seeds');
      text(s, 'Fresh test: 47.4–66.2% lower MAML H100 mean vs. 300 updates', 60, 514, 850, 38, 23, C.purple, true);
    } else if (key === 'reacher_rollouts') {
      header(s, root, 'Reacher: adaptation and recursive prediction', n, 'Original manuscript Figure 2. Curves average 3 seeds and 3 independent trajectory collections.');
      text(s, 'Extended-budget models on out-of-range physical tasks', 60, 80, 850, 42, 24);
      image(s, root, 'paper/figures/reacher_rollouts.png', 32, 137, 896, 365, 'Original manuscript rollout curves at K=20 and K=100 for frozen and adapted predictors');
      text(s, 'K=100: MAML improves H100 mean by 10.68% over fine-tuning.', 60, 514, 855, 38, 24, C.purple, true);
    } else if (key === 'local_global') {
      header(s, root, 'Local accuracy and rollout quality can disagree', n, 'Reacher extended budget, out-of-range tasks, K=20. Values from the archived test summary.');
      const r = data.reacher.find(r => r.arm === 'updates1500' && r.group === 'ood' && r.k === 20);
      text(s, 'One-step predictions use true states. Rollouts use predicted states.', 60, 107, 850, 70, 24);
      table(s, [['Metric', 'MAML', 'Fine-tuning', 'MAML change'], ['One-step NMSE', r.maml.teacher_nmse.mean.toFixed(6), r.finetune.teacher_nmse.mean.toFixed(6), '22.13% lower'], ['Step-100 NMSE', r.maml.h100_nmse.mean.toFixed(6), r.finetune.h100_nmse.mean.toFixed(6), '49.40% higher']], 60, 211, [240, 180, 180, 240], 192, 21);
      text(s, 'Recursive evaluation captures behavior\nthat local accuracy misses.', 65, 449, 835, 90, 28, C.purple, true);
    } else if (key === 'conclusion') {
      header(s, root, 'When MAML helps world-model prediction', n, 'Evidence scope: observed-state dynamics in two simulators. Control returns need separate evaluation.');
      text(s, 'MAML learns useful few-shot adaptation', 65, 116, 840, 55, 30, C.purple, true);
      text(s, 'Cartpole: 24.85% lower combination-task mean at K=100', 65, 218, 830, 55, 24);
      text(s, 'Reacher: 10.68% lower out-of-range mean at K=100', 65, 295, 830, 55, 24);
      text(s, 'Ordinary fine-tuning remains stronger at K=20.', 65, 372, 830, 55, 24);
      text(s, 'Support size, source training, and prediction horizon\nshape the value of adaptation.', 65, 464, 830, 83, 27, C.teal);
    } else if (key === 'closing') {
      text(s, 'Thank you', 345, 225, 390, 70, 48, '#4472C4');
      text(s, 'Questions', 405, 318, 270, 45, 29, C.teal);
      text(s, 'Zeqi Li, Shengnan Cai, and Zhaotan Lin', 245, 430, 650, 42, 22, C.purple);
      text(s, 'github.com/ArthasL1/adaptive-world-models', 245, 485, 650, 40, 21, C.blue);
      text(s, `${n}/${TOTAL}`, 882, 565, 58, 27, 15.56, C.purple);
      s.speakerNotes.text = 'Questions. See the complete tables on slides 12 and 15 when useful.\n\n' + (input.qaText || 'See presentation/qa_notes.md.');
    } else if (key === 'cartpole_full' || key === 'reacher_full') {
      const cp = key === 'cartpole_full';
      header(s, root, `${cp ? 'Cartpole' : 'Reacher'}: complete final comparisons`, n, 'Mean ± SD over 3 trained seeds after collection averaging. H100 is the step-100 endpoint error.');
      const rows = cp ? data.cartpole : data.reacher.filter(r => r.arm === 'updates1500');
      const ft = cp ? 'pooled164' : 'finetune';
      const full = table(s, [['K / group', 'MAML mean', 'FT mean', 'MAML p95', 'FT p95'], ...rows.map(r => [`${r.k} / ${groupName(r.group)}`, summary(r, 'maml', 'h100_nmse'), summary(r, ft, 'h100_nmse'), summary(r, 'maml', 'h100_p95'), summary(r, ft, 'h100_p95')])], 30, 134, [220, 170, 170, 170, 170], 360, 18);
      full.cells.block({ row: cp ? 5 : 6, column: 0, rowCount: 1, columnCount: 5 }).assign({ fill: '#F4EAF4' });
      full.cells.block({ row: cp ? 5 : 6, column: 1, rowCount: 1, columnCount: 1 }).assign({ textStyle: { bold: true, color: C.purple } });
      text(s, cp ? 'K=100 combinations favor MAML on mean and p95.' : 'K=100 out-of-range mean favors MAML.', 60, 510, 850, 35, 23, C.teal);
    } else if (key === 'context') {
      header(s, root, 'Research foundations and contribution', n, 'Scope: observed-state dynamics and recorded-action rollouts. Control returns require a separate study.');
      table(s, [['Research foundation', 'Connection to this project'], ['MAML · Finn et al. (2017)', 'An initialization optimized for adaptation'], ['Nagabandi et al. (2019)', 'Meta-learned dynamics adaptation'], ['World Models · Ha and\nSchmidhuber (2018)', 'Learned dynamics for imagined trajectories'], ['Control Suite · Tassa et al. (2018)', 'Established physical environments']], 60, 110, [375, 465], 300, 21);
      text(s, 'Our contribution: controlled evidence about when adaptation helps', 60, 440, 840, 72, 26, C.purple, true);
      text(s, 'Paired data, resource controls, recursive and tail-error evaluation.', 60, 516, 840, 35, 22);
    }
    if (key !== 'closing') {
      const t = talk.slides[index];
      s.speakerNotes.text = `${t.script}\n\nDelivery cue: ${t.cue}\n\nSources:\n${t.sources.join('\n')}${t.note ? '\n\n'+t.note : ''}`;
    }
  }
  return { slideCount: presentation.slides.items.length, updated: [from + 1, to + 1], canvas: [960, 600] };
}
