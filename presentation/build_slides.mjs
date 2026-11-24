// Invoke buildSlides inside the connected Artifact Session.
// Input: { talk, data, from, to, qaText? }, with zero-based inclusive indexes.
// All data charts and tables remain native and editable.

const C = { navy: '#102B3F', teal: '#087F8C', blue: '#55758C', light: '#DCE6EC',
  ink: '#173448', muted: '#496172', paper: '#FFFFFF', orange: '#A65326' };

function text(slide, value, x, y, w, h, size = 28, color = C.ink, bold = false) {
  const shape = slide.shapes.add({ geometry: 'textbox',
    position: { left: x, top: y, width: w, height: h }, fill: 'none',
    line: { fill: 'none', width: 0 } });
  shape.text = value;
  shape.text.style = { fontFamily: 'Arial', fontSize: size, color, bold };
  return shape;
}

function page(presentation, title, number, source = '') {
  const slide = presentation.slides.add({ width: 1280, height: 720 });
  slide.background.fill = C.paper;
  text(slide, title, 64, 42, 1150, 108, 43, C.navy, true);
  if (source) text(slide, source, 68, 653, 1110, 42, 18, C.muted);
  text(slide, String(number), 1190, 659, 45, 28, 18, C.muted);
  return slide;
}

function table(slide, values, x, y, widths, height, size = 25) {
  const result = slide.tables.add({ rows: values.length, columns: widths.length,
    left: x, top: y, width: widths.reduce((a, b) => a + b, 0), height,
    columnWidths: widths, values });
  result.borders.assign({ fill: C.light, width: 1, style: 'solid' });
  result.cells.block({ row: 0, column: 0, rowCount: values.length, columnCount: widths.length }).assign({
    fill: '#FFFFFF', textStyle: { fontFamily: 'Arial', fontSize: size, color: C.ink },
    margins: { left: 12, right: 10, top: 10, bottom: 10 }
  });
  result.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: widths.length }).assign({
    fill: C.navy, textStyle: { fontFamily: 'Arial', fontSize: size, color: '#FFFFFF', bold: true }
  });
  return result;
}

function bar(slide, categories, series, { x = 60, y = 175, w = 820, h = 415,
  max = null, format = '0.00', axisTitle = 'Error (lower is better)', labels = true } = {}) {
  return slide.charts.add('bar', {
    position: { left: x, top: y, width: w, height: h }, categories,
    series: series.map((s, i) => ({ ...s, fill: s.fill || [C.teal, C.blue][i], valuesFormatCode: format })),
    hasLegend: true, legend: { position: 'bottom', overlay: false,
      textStyle: { typeface: 'Arial', fontSize: 23, fill: C.ink } },
    barOptions: { direction: 'column', grouping: 'clustered', gapWidth: 100, overlap: 0 },
    chartFill: '#FFFFFF', chartLine: { fill: 'none', width: 0 },
    plotAreaFill: '#FFFFFF', plotAreaLine: { fill: 'none', width: 0 },
    xAxis: { textStyle: { typeface: 'Arial', fontSize: 22, fill: C.ink },
      line: { fill: C.light, width: 1 }, majorGridlines: null },
    yAxis: { min: 0, ...(max !== null ? { max } : {}), numberFormatCode: format,
      title: { text: axisTitle, textStyle: { typeface: 'Arial', fontSize: 20, fill: C.muted } },
      textStyle: { typeface: 'Arial', fontSize: 20, fill: C.muted },
      majorGridlines: { style: 'solid', fill: C.light, width: 1 }, line: { fill: 'none', width: 0 } },
    dataLabels: { showValue: labels, position: 'outEnd', numberFormatCode: format,
      textStyle: { typeface: 'Arial', fontSize: 23, bold: true, fill: C.ink } }
  });
}

const mean = (row, method, metric = 'h100_nmse') => row[method][metric].mean;
const summary = (row, method, metric) => `${row[method][metric].mean.toFixed(3)} ± ${row[method][metric].sd.toFixed(3)}`;
const groupName = key => ({ single: 'Single', composition: 'Combination', ood: 'Out of range' })[key];

export async function buildSlides({ presentation, input }) {
  const { talk, data, from, to } = input;
  const cart = (k, group) => data.cartpole.find(r => r.k === k && r.group === group);
  const reach = (k, group, arm = 'updates1500') => data.reacher.find(r => r.k === k && r.group === group && r.arm === arm);
  for (let index = from; index <= to; index++) {
    const n = index + 1;
    let slide;
    if (n === 1) {
      slide = presentation.slides.items.length ? presentation.slides.getItem(0) : presentation.slides.add({ width: 1280, height: 720 });
      if (slide.shapes.items.length === 0) {
        slide.background.fill = C.navy;
        text(slide, 'Few-Shot Dynamics Adaptation\nfor State-Based World Models\nwith MAML', 72, 140, 1120, 260, 56, '#FFFFFF', true);
        text(slide, 'Zeqi Li, Shengnan Cai, and Zhaotan Lin', 76, 470, 1090, 50, 28, '#BCE4DD');
        text(slide, 'CSCI5150  Machine Learning Algorithms and Applications', 76, 530, 1110, 40, 24, '#D3DEE6');
      }
    } else if (n === 2) {
      slide = page(presentation, talk.slides[index].title, n, 'State-based dynamics prediction in DeepMind Control Suite (Tassa et al., 2018)');
      text(slide, 'Can a few new transitions restore useful predictions\nwhen the physical environment changes?', 70, 155, 1130, 90, 33, C.ink, true);
      text(slide, 'Next state = f(current state, action)', 72, 280, 1110, 70, 44, C.teal, true);
      text(slide, 'Recursive prediction feeds each predicted state into the next step.', 72, 360, 1120, 70, 28);
      text(slide, 'Cartpole', 72, 470, 500, 45, 32, C.navy, true);
      text(slide, 'Actuator gain and damping', 72, 528, 520, 60, 28);
      text(slide, 'Reacher', 690, 470, 500, 45, 32, C.navy, true);
      text(slide, 'Shoulder and wrist actuator gains', 690, 528, 510, 80, 28);
    } else if (n === 3) {
      slide = page(presentation, talk.slides[index].title, n, 'MAML: Finn et al. (2017). Dynamics adaptation: Nagabandi et al. (2019).');
      text(slide, 'MAML', 74, 166, 480, 45, 34, C.teal, true);
      text(slide, 'Inner updates fit support data.\nThe outer objective scores query\npredictions after adaptation.', 74, 228, 520, 155, 29);
      text(slide, 'Ordinary pretraining', 700, 166, 510, 45, 34, C.blue, true);
      text(slide, 'Training fits pooled source data.\nTest-time fine-tuning uses the\nsame target support samples.', 700, 228, 510, 155, 29);
      text(slide, 'Inner update:  θ′ = θ − α ∇θ Lsupport(θ)', 74, 420, 1120, 65, 36, C.navy, true);
      text(slide, 'Exact second-order MAML. Shared residual network: 2 layers, 64 units.', 74, 510, 1120, 65, 26);
      text(slide, 'Frozen controls measure adaptation gains for both methods.', 74, 585, 1120, 50, 27, C.teal, true);
    } else if (n === 4) {
      slide = page(presentation, talk.slides[index].title, n, 'K counts adaptation labels. Supports come from a 400-transition candidate pool.');
      table(slide, [['Stage', 'Purpose'], ['Source tasks', 'Train the initialization'], ['Validation tasks', 'Select checkpoints and adaptation settings'], ['New test tasks', 'Evaluate the fixed choices on fresh trajectories']], 72, 165, [300, 836], 265, 27);
      text(slide, '3 trained seeds × 3 independent trajectory collections', 74, 465, 1130, 45, 30, C.teal, true);
      text(slide, 'K = 20 / 100     Same supports and queries across methods', 74, 525, 1130, 45, 27);
      text(slide, 'One-step error, step-100 endpoint error, and p95', 74, 582, 1130, 45, 27);
    } else if (n === 5) {
      slide = page(presentation, talk.slides[index].title, n, 'Test MSE after 5 validation-tuned updates. Means over 3 trained seeds. Equal source-label budgets.');
      bar(slide, data.sine.map(r => `K = ${r.k}`), [
        { name: 'MAML', values: data.sine.map(r => r.maml.mean) },
        { name: 'Fine-tuning', values: data.sine.map(r => r.pretrained.mean) }
      ], { max: 2.5, format: '0.000', axisTitle: 'Test MSE' });
      text(slide, '74.8–93.1%', 920, 210, 320, 70, 44, C.teal, true);
      text(slide, 'lower test error', 925, 292, 300, 50, 28);
      text(slide, 'All three seeds agree\nat every support size.', 925, 388, 290, 105, 27);
      text(slide, 'Frozen MSE: 2.942 for MAML and 2.934 for pretraining', 76, 594, 1130, 45, 26, C.muted);
    } else if (n === 6) {
      slide = page(presentation, talk.slides[index].title, n, 'Combination tasks. H100 means over 3 seeds and 3 collections. Full source draws match: 984,000/seed.');
      const rows = [cart(20, 'composition'), cart(100, 'composition')];
      bar(slide, ['K = 20', 'K = 100'], [
        { name: 'MAML', values: rows.map(r => mean(r, 'maml')) },
        { name: 'Fine-tuning', values: rows.map(r => mean(r, 'pooled164')) }
      ], { max: 0.65, format: '0.000', axisTitle: 'H100 normalized error' });
      text(slide, '24.85%', 920, 205, 300, 70, 48, C.teal, true);
      text(slide, 'lower mean at K=100', 920, 285, 300, 78, 28);
      text(slide, '8.79% lower p95\nAll seed averages agree', 920, 390, 300, 100, 26);
      text(slide, 'Collection agreement varies. Extreme errors can still be larger.', 76, 594, 1130, 45, 25, C.muted);
    } else if (n === 7) {
      slide = page(presentation, talk.slides[index].title, n, 'Best validation checkpoint within each budget. Same source data, architecture, loss, and selection rule.');
      const groups = ['single', 'composition', 'ood'];
      bar(slide, ['Single', 'Combination', 'Out of range'], [
        { name: 'MAML: 300 updates', values: groups.map(g => mean(reach(100, g, 'updates300'), 'maml')), fill: C.blue },
        { name: 'MAML: 1,500 updates', values: groups.map(g => mean(reach(100, g), 'maml')), fill: C.teal }
      ], { max: 0.75, format: '0.000', axisTitle: 'H100 normalized error' });
      text(slide, '47.4–66.2%', 910, 200, 330, 70, 44, C.teal, true);
      text(slide, 'lower MAML mean error\nacross groups and K', 915, 285, 305, 120, 28);
      text(slide, 'Every seed/collection cell\nimproves in mean and tails.', 915, 430, 305, 105, 25);
      text(slide, 'Chart: K=100. Both methods received the larger training budget.', 76, 594, 1130, 45, 26, C.muted);
    } else if (n === 8) {
      slide = page(presentation, talk.slides[index].title, n, 'Out-of-range tasks. Extended budget for both methods. H100 means over 3 seeds and 3 collections.');
      const rows = [reach(20, 'ood'), reach(100, 'ood')];
      bar(slide, ['K = 20', 'K = 100'], [
        { name: 'MAML', values: rows.map(r => mean(r, 'maml')) },
        { name: 'Fine-tuning', values: rows.map(r => mean(r, 'finetune')) }
      ], { max: 0.6, format: '0.000', axisTitle: 'H100 normalized error' });
      text(slide, '10.68%', 920, 205, 300, 70, 48, C.teal, true);
      text(slide, 'lower mean at K=100', 920, 285, 300, 78, 28);
      text(slide, '3/3 seed averages\n3/3 collection averages\n8/9 paired cells', 920, 390, 300, 135, 27);
      text(slide, 'p95 improves 2.49%, with mixed agreement. Fine-tuning leads in range.', 76, 594, 1130, 45, 25, C.muted);
    } else if (n === 9) {
      slide = page(presentation, talk.slides[index].title, n, 'Reacher out-of-range tasks, K=20. Each metric independently normalizes fine-tuning to 100.');
      const row = reach(20, 'ood');
      const metrics = ['teacher_nmse', 'h100_nmse'];
      bar(slide, ['One-step', 'Step 100'], [
        { name: 'MAML', values: metrics.map(m => 100 * mean(row, 'maml', m) / mean(row, 'finetune', m)) },
        { name: 'Fine-tuning', values: [100, 100] }
      ], { max: 180, format: '0', axisTitle: 'Relative error (FT = 100)' });
      text(slide, '22.13% lower', 910, 200, 325, 60, 35, C.teal, true);
      text(slide, 'one-step error', 915, 272, 310, 50, 28);
      text(slide, '49.40% higher', 910, 370, 325, 60, 35, C.orange, true);
      text(slide, 'step-100 error', 915, 440, 310, 50, 28);
      text(slide, 'Recursive evaluation captures behavior that local accuracy misses.', 76, 594, 1130, 45, 27, C.navy, true);
    } else if (n === 10) {
      slide = page(presentation, talk.slides[index].title, n, 'Evidence scope: observed-state dynamics in two simulators. Planning and control returns remain open.');
      text(slide, 'MAML learns useful few-shot adaptation', 74, 175, 1120, 65, 38, C.teal, true);
      text(slide, 'Cartpole: 24.85% lower combination-task mean at K=100', 76, 283, 1120, 60, 29);
      text(slide, 'Reacher: 10.68% lower out-of-range mean at K=100', 76, 362, 1120, 60, 29);
      text(slide, 'Ordinary fine-tuning remains stronger at K=20.', 76, 446, 1120, 60, 29);
      text(slide, 'Support size, source training, and prediction horizon\nshape the value of adaptation.', 76, 543, 1120, 90, 31, C.navy, true);
    } else if (n === 11) {
      slide = page(presentation, 'Questions', n);
      text(slide, 'When does adaptation improve\na world model’s future predictions?', 76, 225, 1120, 160, 46, C.navy, true);
      text(slide, 'Zeqi Li, Shengnan Cai, and Zhaotan Lin', 80, 476, 1100, 50, 28, C.muted);
      text(slide, 'Code and report: github.com/ArthasL1/adaptive-world-models', 80, 550, 1100, 55, 25, C.teal);
      slide.speakerNotes.text = '9:00-10:00. Keep answers to about 20-30 seconds. The repository may require access. Backup tables follow.\n\n' + (input.qaText || 'See presentation/qa_notes.md for prepared answers.');
    } else if (n === 12 || n === 13) {
      const isCart = n === 12;
      slide = page(presentation, `${isCart ? 'Cartpole' : 'Reacher'}: complete final comparisons`, n, 'Mean ± SD across 3 trained seeds after averaging 3 collections. Lower is better. Backup material.');
      const rows = isCart ? data.cartpole : data.reacher.filter(r => r.arm === 'updates1500');
      const ft = isCart ? 'pooled164' : 'finetune';
      table(slide, [['K / group', 'MAML mean', 'FT mean', 'MAML p95', 'FT p95'], ...rows.map(r => [
        `${r.k} / ${groupName(r.group)}`, summary(r, 'maml', 'h100_nmse'), summary(r, ft, 'h100_nmse'),
        summary(r, 'maml', 'h100_p95'), summary(r, ft, 'h100_p95')
      ])], 62, 170, [270, 222, 222, 222, 222], 405, 22);
      text(slide, 'H100 is the normalized endpoint error at step 100.', 72, 590, 1120, 50, 26, C.muted);
      slide.speakerNotes.text = `${isCart ? 'Cartpole matched-source-draw comparison' : 'Reacher extended-budget comparison'}. All groups and both support sizes. Source: ${isCart ? 'results/cartpole_fairness_v1/test/summary.csv' : 'results/reacher_budget_v1/test/summary.csv'}. p95 values are calculated within group/seed/collection cells before aggregation. SD summarizes three trained seeds, not nine independent models.`;
    } else if (n === 14) {
      slide = page(presentation, 'Research context and evaluation scope', n);
      text(slide, 'Research foundations', 74, 156, 1100, 50, 32, C.navy, true);
      text(slide, 'Finn et al. (2017)  Model-Agnostic Meta-Learning\nNagabandi et al. (2019)  Meta-learned dynamics adaptation\nTassa et al. (2018)  DeepMind Control Suite\nHa and Schmidhuber (2018)  World Models', 76, 220, 1130, 190, 27);
      text(slide, 'Scope of the evidence', 74, 435, 1100, 50, 32, C.navy, true);
      text(slide, 'Observed states, fixed task parameters, recursive prediction.\nFull source draws match. Selected iterations and compute can differ.\nPerception, planning, and control returns need separate evaluation.', 76, 500, 1120, 130, 25);
      slide.speakerNotes.text = 'References: Finn et al. (2017), https://proceedings.mlr.press/v70/finn17a.html. Nagabandi et al. (2019), https://arxiv.org/abs/1803.11347. Tassa et al. (2018), https://arxiv.org/abs/1801.00690. Ha and Schmidhuber (2018), https://arxiv.org/abs/1803.10122. Complete related work appears in paper/references.bib. AI assistance supported code, experiments, literature retrieval, and manuscript/presentation preparation. The team should review the claims and applicable course disclosure requirements.';
    }
    if (n <= 10) {
      const info = talk.slides[index];
      slide.speakerNotes.text = `${info.window} (${info.seconds} seconds)\n\n${info.script}\n\nDelivery cue: ${info.cue}\n\nSources:\n${info.sources.join('\n')}`;
    }
  }
  return { slideCount: presentation.slides.items.length, authored: [from + 1, to + 1] };
}
