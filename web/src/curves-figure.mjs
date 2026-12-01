// Training and validation curves on experiments.html, drawn from the "training-curves" chart data
// (experiments-page.mjs trainingCurves). A method switch picks the method; each of its panels is a
// line chart with the page's hover readout and data table, training in --series-1 and validation in
// --series-2 whichever panel they are in, so a color always means the same split.
import { lineChart } from './experiments.mjs';
import { caption, html, segmented } from './probes.mjs';

const SERIES_SLOT = { Training: 1, Validation: 2 };

export function renderCurvesFigure(figure, spec) {
  figure.classList.add('probe-figure', 'curves-figure');
  figure.replaceChildren();
  caption(figure, 'Training and validation curves',
    'Pick a method. Panels share a y-axis only when both curves measure the same thing; hover or use the arrow keys to read values.');
  const state = { method: spec.methods[0].key };
  const controls = html('div', { class: 'probe-controls' });
  controls.append(segmented('Method', spec.methods.map(m => [m.key, m.short]), state.method, value => { state.method = value; render(); }));
  const note = html('p', { class: 'curves-note', 'aria-live': 'polite' });
  const panels = html('div', { class: 'curves-panels' });
  figure.append(controls, note, panels);
  if (spec.missing.length) figure.append(html('p', { class: 'curves-missing' },
    `Not drawn yet: ${spec.missing.join('; ')}. Their per-epoch logs are on the machine that trained them; `
    + 'running experiments/training_curves.py there adds them.'));

  function render() {
    const method = spec.methods.find(m => m.key === state.method);
    note.textContent = method.note;
    panels.replaceChildren();
    for (const panel of method.panels) {
      const chart = html('figure', { class: 'chart' });
      panels.append(chart);
      // Training is always --series-1 and validation --series-2, whichever panel they are in.
      lineChart(chart, { ...panel, colors: panel.series.map(s => `var(--series-${SERIES_SLOT[s.name] ?? 1})`) });
    }
  }
  render();
}
