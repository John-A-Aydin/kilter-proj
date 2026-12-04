// Builds experiments.html from experiments/README.md and the committed results/, so the
// page always matches the write-up. A `<!-- chart: name -->` line in the README places a chart.
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Marked } from 'marked';
import { BOARD_HEIGHT, BOARD_WIDTH, outlinePath } from './src/board-config.mjs';

const web = path.dirname(fileURLToPath(import.meta.url));
const repo = path.dirname(web);
export const REPOSITORY = 'https://github.com/John-A-Aydin/kilter-proj';

// Relative links in the README point into the repository; on the site they go to GitHub.
export function repositoryLink(href, from = 'experiments/') {
  if (/^([a-z][a-z0-9+.-]*:|#|\/)/i.test(href)) return href;
  const url = new URL(href, `https://repository.invalid/${from}`);
  return `${REPOSITORY}/blob/main${url.pathname}${url.hash}`;
}

export function slug(text) {
  return text.toLowerCase().replace(/<[^>]+>/g, '').replace(/&[a-z]+;|&#\d+;/g, '')
    .replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

export function renderMarkdown(markdown) {
  const headings = [];
  const used = new Set();
  const marked = new Marked({
    renderer: {
      heading({ tokens, depth }) {
        const html = this.parser.parseInline(tokens);
        let id = slug(html);
        for (let n = 2; used.has(id); n++) id = `${slug(html)}-${n}`;
        used.add(id);
        if (depth <= 3) headings.push({ id, depth, html });
        return `<h${depth} id="${id}">${html}</h${depth}>\n`;
      },
      link({ href, title, tokens }) {
        const titled = title ? ` title="${title}"` : '';
        return `<a href="${repositoryLink(href)}"${titled}>${this.parser.parseInline(tokens)}</a>`;
      },
    },
  });
  const html = marked.parse(markdown)
    .replace(/<!--\s*chart:\s*([a-z0-9-]+)\s*-->/g, '<figure class="chart" data-chart="$1"></figure>')
    .replace(/<table>/g, '<div class="table-scroll"><table>').replace(/<\/table>/g, '</table></div>');
  return { html, headings };
}

// Python's csv module ends lines with \r\n, so both endings are accepted.
export function parseCsv(text) {
  const [header, ...lines] = text.trim().split(/\r?\n/);
  if (text.includes('"')) throw new Error('Quoted CSV fields are not supported');
  const keys = header.split(',');
  return lines.map(line => Object.fromEntries(line.split(',').map((value, i) => [keys[i], value])));
}

const mean = values => values.reduce((a, b) => a + b, 0) / values.length;

// Mean of `field` for each [method, name] series at each grade, over every matching row (the seeds).
function byGrade(rows, series, field) {
  const xs = [...new Set(rows.map(r => Number(r.grade)))].sort((a, b) => a - b);
  return {
    x: xs,
    series: series.map(([method, name]) => ({
      name,
      values: xs.map(grade => {
        const matching = rows.filter(r => r.method === method && Number(r.grade) === grade);
        if (!matching.length) throw new Error(`No ${field} for ${method} at V${grade}`);
        return mean(matching.map(r => Number(r[field])));
      }),
    })),
  };
}

// Methods in the grading table and matrix, from the weakest baseline to the best model.
export const GRADING_METHODS = [
  ['mean_at_angle', 'Training mean at that angle'], ['bag_linear', 'Bag of holds, ridge'],
  ['untrained_mlp', 'Untrained model, MLP head'], ['bag_mlp', 'Bag of holds, MLP head (main baseline)'],
  ['model_linear', 'null_rule_16, ridge'], ['bayes', 'null_rule_16, Bayes over grades'], ['model_mlp', 'null_rule_16, MLP head'],
  // The frozen LSTM generator, read the same three ways.
  ['lstm_linear', 'LSTM generator, ridge'], ['lstm_bayes', 'LSTM generator, Bayes over grades'], ['lstm_mlp', 'LSTM generator, MLP head'],
  // The transformer with body-sized convolutions over the board (experiments/conv_grading.py): its
  // likelihood, and its hidden state plus the convolution's own view of the climb.
  ['conv_bayes', 'Transformer + convolution, Bayes over grades', 'conv_grading'],
  ['conv_board_mlp', 'Transformer + convolution, MLP head + board read', 'conv_grading'],
  // The same model trained on Kilter, Tension and MoonBoard climbs (experiments/multiboard.py), on Kilter.
  ['mbconv_bayes', 'Transformer + convolution, trained on every board, Bayes over grades', 'conv_grading'],
  ['mbconv_board_mlp', 'Transformer + convolution, trained on every board, MLP head + board read', 'conv_grading'],
  // Trained for grading by their own scripts: trees, a CNN on the board image, an encoder from scratch,
  // and the generator fine-tuned.
  ['lightgbm', 'LightGBM, bag of holds + geometry'], ['cnn', 'CNN on the board image (Heijari 2026)'], ['bert', 'BERT-style encoder, trained for grading'],
  ['finetuned', 'null_rule_16, fine-tuned for grading'],
  // The transformer with convolutions, fine-tuned the same way (experiments/conv_finetune_grader.py).
  ['conv_finetuned', 'Transformer + convolution, fine-tuned for grading', 'conv_grading'],
  ['mbconv_finetuned', 'Transformer + convolution, trained on every board, fine-tuned for grading', 'conv_grading'],
];

// Short names for the method buttons.
const GRADING_SHORT = { mean_at_angle: 'Mean at angle', bag_linear: 'Bag, ridge', untrained_mlp: 'Untrained, MLP',
  bag_mlp: 'Bag, MLP', model_linear: 'Model, ridge', bayes: 'Model, Bayes', model_mlp: 'Model, MLP',
  lstm_linear: 'LSTM, ridge', lstm_bayes: 'LSTM, Bayes', lstm_mlp: 'LSTM, MLP',
  conv_bayes: 'Conv, Bayes', conv_board_mlp: 'Conv, MLP + board',
  mbconv_bayes: 'Conv, all boards, Bayes', mbconv_board_mlp: 'Conv, all boards, MLP + board', mbconv_finetuned: 'Conv, all boards, fine-tuned',
  lightgbm: 'LightGBM', cnn: 'CNN', bert: 'BERT', finetuned: 'Fine-tuned', conv_finetuned: 'Conv, fine-tuned' };

// Predicted against true grade for every grading method and test subset, from each method's
// results/<folder>/confusion.json (grade_climbs unless the method names another), with its RMSE and
// MAE from that folder's summary.json. Every folder must score the same test subsets.
export async function gradingConfusion(root = repo) {
  const folders = [...new Set(GRADING_METHODS.map(([, , folder = 'grade_climbs']) => folder))];
  const loaded = Object.fromEntries(await Promise.all(folders.map(async folder => {
    const read = file => readFile(path.join(root, 'results', folder, file), 'utf8').then(JSON.parse);
    return [folder, { confusion: await read('confusion.json'), summary: await read('summary.json') }];
  })));
  const { summary: main, confusion: { grades } } = loaded.grade_climbs;
  for (const [folder, { summary, confusion }] of Object.entries(loaded)) {
    const rows = Object.fromEntries(Object.entries(summary.subsets).map(([key, subset]) => [key, subset.rows]));
    if (JSON.stringify(rows) !== JSON.stringify(Object.fromEntries(Object.entries(main.subsets).map(([key, subset]) => [key, subset.rows])))
      || JSON.stringify(confusion.grades) !== JSON.stringify(grades)) throw new Error(`${folder}: different test subsets or grades from grade_climbs`);
  }
  const subsets = Object.entries(main.subsets).map(([key, subset]) => ({
    key, suffix: subset.suffix, rows: subset.rows,
    label: key === 'all' ? 'All' : `Over ${key.match(/\d+/)[0]} ascents` }));
  const counts = {}, rmse = {}, mae = {}, seeds = {};
  for (const [key, , folder = 'grade_climbs'] of GRADING_METHODS) {
    const { confusion, summary } = loaded[folder];
    counts[key] = {}; rmse[key] = {}; mae[key] = {};
    seeds[key] = summary.per_seed[key].length;
    for (const subset of subsets) {
      const matrix = confusion.methods[key]?.[subset.key];
      if (!matrix || matrix.length !== confusion.grades.length || matrix.some(row => row.length !== confusion.grades.length
        || row.some(v => !Number.isFinite(v) || v < 0))) throw new Error(`grade_climbs confusion: bad matrix for ${key} ${subset.key}`);
      const total = matrix.flat().reduce((a, b) => a + b, 0);
      if (Math.abs(total - subset.rows) > 0.01) throw new Error(`grade_climbs confusion: ${key} ${subset.key} counts ${total}, not ${subset.rows} rows`);
      counts[key][subset.key] = matrix.map(row => row.map(v => Math.round(v * 1000) / 1000));
      rmse[key][subset.key] = summary.methods[key][`rmse${subset.suffix}`].mean;
      mae[key][subset.key] = summary.methods[key][`mae${subset.suffix}`].mean;
    }
  }
  return {
    kind: 'grading', grades, minRows: 20, defaultMethod: 'model_mlp', seeds, counts, rmse, mae,
    methods: GRADING_METHODS.map(([key, label]) => ({ key, label, short: GRADING_SHORT[key] })),
    subsets: subsets.map(({ key, label, rows }) => ({ key, label: key === 'all' ? 'All test climbs' : label, rows })),
    title: 'Predicted against true grade',
    subtitle: 'Each row is one true grade; its cells show where that grade’s test climbs were predicted, rounded to the nearest grade, '
      + 'as a share of the row. A good grader is dark along the diagonal. Rows with fewer than 20 climbs are faded. Mean of three seeds.',
  };
}

// Training and validation curves from experiments/training_curves.py: for each method, one line
// chart per panel, each series the mean over the seeds that reached that step (seeds can stop early).
export async function trainingCurves(root = repo) {
  const folder = path.join(root, 'results/training_curves');
  const meta = JSON.parse(await readFile(path.join(folder, 'methods.json'), 'utf8'));
  const rows = parseCsv(await readFile(path.join(folder, 'curves.csv'), 'utf8'));
  const methods = meta.methods.map(method => ({
    key: method.key, short: method.short, label: method.label, group: method.group, note: method.note,
    panels: method.panels.map(panel => {
      const own = rows.filter(r => r.method === method.key && r.panel === panel.key);
      const x = [...new Set(own.map(r => Number(r.step)))].sort((a, b) => a - b);
      if (!x.length) throw new Error(`training_curves: no rows for ${method.key} ${panel.key}`);
      return {
        title: `${method.label}: ${panel.title.charAt(0).toLowerCase()}${panel.title.slice(1)}`,
        subtitle: `${panel.unit}, by ${panel.x_label.toLowerCase()}; ${(method.seeds ?? meta.seeds).length === 1
          ? `seed ${(method.seeds ?? meta.seeds)[0]} only` : `mean of seeds ${(method.seeds ?? meta.seeds).join(', ')}`}`,
        x, xLabels: x.map(String), digits: panel.digits, zero: false,
        series: panel.series.map(series => ({ name: series.name, values: x.map(step => {
          const values = own.filter(r => r.series === series.key && Number(r.step) === step).map(r => Number(r.value));
          if (!values.length || !values.every(Number.isFinite)) throw new Error(`training_curves: ${method.key} ${panel.key} ${series.key} has no value at ${step}`);
          return mean(values);
        }) })),
      };
    }),
  }));
  return { kind: 'curves', methods, missing: meta.missing.map(m => m.label) };
}

// The generators compared in experiments/generation_baselines.py, after the real climbs.
export const GENERATION_SERIES = [
  ['real', 'Real held-out climbs'], ['transformer', 'Transformer (null_rule_16)'], ['lstm', 'LSTM'], ['xgboost', 'XGBoost'],
];

export async function chartData(root = repo) {
  const read = file => readFile(path.join(root, 'results', file), 'utf8').then(parseCsv);
  const samples = (await read('compare_models/samples_by_grade.csv'))
    .filter(r => r.model === 'climb_v2_d192' && r.split === 'test');
  const holdsSeries = [
    ['real', 'Real held-out climbs'], ['v2_scratch_unconstrained', 'Large model, no rules'],
    ['v2_scratch', 'Large model, with rules'], ['baseline_scratch', 'Baseline'],
  ];
  const grading = (await read('grade_climbs/by_grade.csv')).filter(r => Number(r.grade) <= 12);
  const gradingSeries = [
    ['finetuned', 'null_rule_16, fine-tuned'], ['bert', 'BERT-style encoder'],
    ['model_mlp', 'null_rule_16, MLP head'], ['bag_mlp', 'Bag of holds, MLP head'],
  ];
  // Generated from nothing with the decoding rules, against the real climbs of the same cells (the
  // prompts are the same for every model, so the transformer's real rows stand for all of them).
  const generation = (await read('generation_baselines/samples_by_grade.csv'))
    .filter(r => r.split === 'test' && (r.method === 'scratch' || (r.method === 'real' && r.model === 'transformer')))
    .map(r => ({ ...r, method: r.method === 'real' ? 'real' : r.model }));
  // Validation curves of experiments/conv_transformer.py on seed 42, the seed every configuration ran on.
  // Epoch 1 is left out: at about 43 nats it would flatten the differences that matter.
  const epochs = (await read('conv_transformer/epochs.csv')).filter(r => r.seed === '42' && Number(r.epoch) >= 2);
  const convSeries = [['transformer', 'Transformer, no convolution'], ['local11_c32', 'Kernel 11 x 11 (1.1 m)'],
    ['body23_c32', 'Kernel 23 x 23 (2.34 m)']];
  const epochNumbers = [...new Set(epochs.map(r => Number(r.epoch)))].sort((a, b) => a - b);
  // Kilter validation of experiments/multiboard.py's 16-epoch runs on seed 42, against the same models
  // trained on Kilter alone (conv_transformer's control and body23_c32). Epoch 1 is left out, as above.
  const boardEpochs = (await read('multiboard/epochs.csv')).filter(r => r.seed === '42' && Number(r.epoch) >= 2);
  const boardSeries = [
    [epochs, 'transformer', 'Transformer, Kilter only'], [boardEpochs, 'multiboard_nostop', 'Transformer, every board'],
    [epochs, 'body23_c32', 'Transformer + convolution, Kilter only'],
    [boardEpochs, 'multiboard_conv_nostop', 'Transformer + convolution, every board'],
  ];
  return {
    'multiboard-validation-by-epoch': {
      title: 'Kilter validation nats per climb after each epoch',
      subtitle: 'Trained on Kilter alone or on every board; mean over the three given-hold modes with the decoding rules, lower is better; seed 42, epochs 2 to 16',
      xLabel: epoch => `${epoch}`, digits: 2, zero: false, x: epochNumbers,
      series: boardSeries.map(([rows, config, name]) => ({ name, values: epochNumbers.map(epoch => {
        const row = rows.find(r => r.config === config && Number(r.epoch) === epoch);
        if (!row) throw new Error(`no epoch ${epoch} for ${config} on seed 42`);
        return Number(row.validation_selection_nll_rules);
      }) })),
    },
    'conv-validation-by-epoch': {
      title: 'Validation nats per climb after each epoch',
      subtitle: 'Mean over the three given-hold modes with the decoding rules, lower is better; seed 42, epochs 2 to 16',
      xLabel: epoch => `${epoch}`, digits: 2, zero: false, x: epochNumbers,
      series: convSeries.map(([config, name]) => ({ name, values: epochNumbers.map(epoch => {
        const row = epochs.find(r => r.config === config && Number(r.epoch) === epoch);
        if (!row) throw new Error(`conv_transformer epochs.csv: no epoch ${epoch} for ${config} on seed 42`);
        return Number(row.validation_selection_nll_rules);
      }) })),
    },
    'generation-holds-by-grade': {
      title: 'Holds per climb by grade, by generator',
      subtitle: 'Mean holds in climbs generated from nothing with the decoding rules, and in the real test climbs of the same cells; mean of three seeds',
      xLabel: grade => `V${grade}`, digits: 1, zero: false,
      ...byGrade(generation, GENERATION_SERIES, 'holds'),
    },
    'generation-feet-by-grade': {
      title: 'Foot holds per climb by grade, by generator',
      subtitle: 'Mean foot-only holds in the same climbs; test split, mean of three seeds',
      xLabel: grade => `V${grade}`, digits: 1, zero: true,
      ...byGrade(generation, GENERATION_SERIES, 'feet'),
    },
    'holds-by-grade': {
      title: 'Holds per climb by grade',
      subtitle: 'Mean holds in sampled and real climbs, test split, mean of three seeds',
      xLabel: grade => `V${grade}`, digits: 1, zero: false,
      ...byGrade(samples, holdsSeries, 'holds'),
    },
    // Hold-label probe figures, drawn by src/probes.mjs from probeData() below.
    ...Object.fromEntries(PROBE_FIGURES.map(view => [`probe-${view}`, { kind: 'probe', view }])),
    // Style-tag figures, drawn by src/tag-figures.mjs from tagData() below.
    ...Object.fromEntries(TAG_FIGURES.map(view => [`tags-${view}`, { kind: 'tags', view }])),
    'grading-confusion': await gradingConfusion(root),
    'training-curves': await trainingCurves(root),
    // The attention widget, drawn by src/attention.mjs.
    'attention-climb': await attentionData(root),
    'grading-error': {
      title: 'Grade prediction error by true grade',
      subtitle: 'Test mean absolute error in grades, mean of three seeds; V13 and above have under 20 climbs and are left out',
      xLabel: grade => `V${grade}`, digits: 2, zero: true,
      ...byGrade(grading, gradingSeries, 'mae'),
    },
  };
}

export const PROBE_FIGURES = ['scores', 'boards', 'confusion', 'projection', 'grip'];
export const TAG_FIGURES = ['gain', 'steering', 'scatter'];
const TAG_MODEL = 'null_rule_16_tags';

// What the style-tag figures need from results/tag_conditioning/summary.json, for null_rule_16_tags:
// each tag's likelihood gain per seed, recognizer AUC, steering, and the generated and real
// statistic differences.
export async function tagData(root = repo) {
  const summary = JSON.parse(await readFile(path.join(root, 'results/tag_conditioning/summary.json'), 'utf8'));
  const finite = (value, what) => {
    if (!Number.isFinite(value)) throw new Error(`tag_conditioning summary: ${what} is not a number`);
    return value;
  };
  const likelihood = {};
  for (const [tag, block] of Object.entries(summary.likelihood.per_tag)) {
    const off = block[`${TAG_MODEL}:tags_off`].values, on = block[`${TAG_MODEL}:with_tags`].values;
    likelihood[tag] = { rows: block.rows, seeds: off.map((v, i) => finite(v - on[i], `${tag} gain`)) };
  }
  const steering = summary.steering[TAG_MODEL];
  return {
    tags: summary.tags, seeds: summary.seeds, samples: summary.samples, stats: summary.stats, likelihood,
    auc: Object.fromEntries(summary.tags.map(tag => [tag, finite(summary.recognizer.auc[tag], `${tag} AUC`)])),
    steering: Object.fromEntries(summary.tags.map((tag, t) => {
      const s = steering.per_tag[tag];
      return [tag, { off: s.probability_off, on: s.probability_on, shiftSeeds: s.target_logit_shift_by_seed, statDiff: s.stat_difference }];
    })),
    realDiff: summary.real_stat_difference,
    correlation: finite(steering.stat_correlation_with_real, 'correlation'),
  };
}
// A board hold's outline, as the climb tool draws it (Boardsesh artwork at the same scale), with its center.
function boardHold(id, x, y, outlines) {
  const shape = { cx: x * BOARD_WIDTH, cy: (1 - y) * BOARD_HEIGHT, r: BOARD_WIDTH / 144 * 4, outline: outlines[id] };
  if (!shape.outline) throw new Error(`No outline for hold ${id}`);
  return { id: Number(id), d: outlinePath(shape).replace(/(\.\d)\d+/g, '$1'),
    cx: Math.round(shape.cx * 10) / 10, cy: Math.round(shape.cy * 10) / 10 };
}

const boardOutlines = async () =>
  JSON.parse(await readFile(path.join(web, 'public/vendor/boardsesh/kilter-original-12x12.json'), 'utf8')).outlines;

// The attention widget's data: experiments/attention_climb.py's output for each climb, with every
// board hold's outline. The widget shows the first climb and offers the others.
export const ATTENTION_CLIMBS = ['results/attention_climb/drawing_the_priest_40.json',
  'results/attention_climb/digital_discomfort_45.json'];
export async function attentionData(root = repo) {
  const files = await Promise.all(ATTENTION_CLIMBS.map(async file => JSON.parse(await readFile(path.join(root, file), 'utf8'))));
  const [first] = files;
  // One model and one board, shared by every climb.
  for (const [i, data] of files.entries()) {
    if (data.model.checkpoint_sha256 !== first.model.checkpoint_sha256) throw new Error(`${ATTENTION_CLIMBS[i]} was read by another model`);
    if (JSON.stringify(data.board) !== JSON.stringify(first.board)) throw new Error(`${ATTENTION_CLIMBS[i]} has another board`);
  }
  const outlines = await boardOutlines();
  return { kind: 'attention', model: first.model, climbs: files.map(data => ({ climb: data.climb, modes: data.modes })),
    board: first.board.map(hold => boardHold(hold.id, hold.x, hold.y, outlines)) };
}

// Representations with a held-out prediction for every hold in holds.csv.
const PROBE_REPRESENTATIONS = ['position', 'usage', 'identity', 'hold_vector', 'context'];
// The models whose hold representations were probed: key, results folder, and name.
export const PROBE_MODELS = [['transformer', 'hold_label_probes', 'Transformer'], ['lstm', 'hold_label_probes_lstm', 'LSTM'],
  ['conv', 'hold_label_probes_conv', 'Transformer + convolution'],
  ['multiboard_conv', 'hold_label_probes_multiboard_conv', 'Transformer + convolution, every board']];

// One record per hold for the probe figures: its outline on the board, labels and training uses
// (the same for every model), and for each model its position in the hold-vector projection and
// each probe's held-out prediction (seed 43). The outline is the Boardsesh artwork the climb tool
// draws, placed with the same scale. Each model also brings its scores, recall and confusion.
export async function probeData(root = repo) {
  const outlines = await boardOutlines();
  const number = (row, key) => {
    const value = Number(row[key]);
    if (row[key] === undefined || row[key] === '' || !Number.isFinite(value)) throw new Error(`holds.csv: ${key} is not a number for hold ${row.hold}`);
    return value;
  };
  const loaded = await Promise.all(PROBE_MODELS.map(async ([key, folder, name]) => {
    const results = path.join(root, 'results', folder);
    const summary = JSON.parse(await readFile(path.join(results, 'summary.json'), 'utf8'));
    const rows = parseCsv(await readFile(path.join(results, 'holds.csv'), 'utf8'));
    return { key, name, summary, rows };
  }));
  const [{ summary: first, rows: firstRows }] = loaded;
  // The holds, labels, uses, seeds and folds must be the same, or the models are not comparable.
  const shared = row => [row.hold, row.type, row.grip, row.kickboard, row.uses_hand, row.uses_foot, row.uses_start, row.uses_finish,
    row.hold_vector_grip === ''].join('|');
  for (const { key, summary, rows } of loaded) {
    if (rows.length !== firstRows.length || rows.some((row, i) => shared(row) !== shared(firstRows[i]))) {
      throw new Error(`hold_label_probes: ${key} has different holds, labels or uses`);
    }
    for (const field of ['seeds', 'plot_seed', 'types', 'hand_types', 'repeats', 'labels_sha256']) {
      if (JSON.stringify(summary[field]) !== JSON.stringify(first[field])) throw new Error(`hold_label_probes: ${key} differs in ${field}`);
    }
  }
  const holds = firstRows.map((row, i) => {
    return {
      ...boardHold(row.hold, Number(row.x), Number(row.y), outlines),
      type: row.type, grip: row.grip ? row.grip.split(';').map(Number) : [],
      uses: ['hand', 'foot', 'start', 'finish'].map(role => number(row, `uses_${role}`)),
      pc: Object.fromEntries(loaded.map(({ key, rows }) => [key, [number(rows[i], 'pc1'), number(rows[i], 'pc2')]])),
      kickboard: row.kickboard === '1',
      // Holds outside the grip task (the kickboard foot chips) have no grip prediction.
      pred: Object.fromEntries(loaded.map(({ key, rows }) => [key, Object.fromEntries(PROBE_REPRESENTATIONS.map(name => [name, {
        type: rows[i][`${name}_type`], p: number(rows[i], `${name}_type_probability`),
        grip: rows[i][`${name}_grip`] === '' ? null : number(rows[i], `${name}_grip`),
      }]))])),
    };
  });
  const models = Object.fromEntries(loaded.map(({ key, name, summary }) => {
    const plot = summary.by_seed[summary.plot_seed];
    const seeds = summary.seeds.map(String);
    const perSeed = field => Object.fromEntries(summary.representations.map(rep => [rep, seeds.map(seed => summary.by_seed[seed][rep][field])]));
    return [key, {
      name, mean: summary.mean,
      confusion: Object.fromEntries(summary.representations.map(rep => [rep, plot[rep].type_confusion])),
      handRecall: perSeed('hand_type_recall'), handF1: perSeed('hand_type_f1'),
      constantDirection: plot.null.grip_constant_mean_direction,
    }];
  }));
  return {
    types: first.types, handTypes: first.hand_types, seeds: first.seeds, plotSeed: first.plot_seed, repeats: first.repeats,
    modelOrder: PROBE_MODELS.map(([key]) => key), models, holds,
  };
}

const escapeJson = value => JSON.stringify(value).replace(/</g, '\\u003c');

export async function buildExperimentsPage(output, root = repo) {
  const markdown = await readFile(path.join(root, 'experiments/README.md'), 'utf8');
  // The README's own H1 is replaced by the page header.
  const { html, headings } = renderMarkdown(markdown.replace(/^# .*\n/, ''));
  const charts = await chartData(root);
  for (const [, name] of html.matchAll(/data-chart="([^"]+)"/g)) {
    if (!charts[name]) throw new Error(`experiments/README.md places an unknown chart: ${name}`);
  }
  const serialized = Object.fromEntries(Object.entries(charts).map(([name, { xLabel, ...chart }]) =>
    [name, chart.kind ? chart : { ...chart, xLabels: chart.x.map(xLabel) }]));
  const usesProbes = /data-chart="probe-/.test(html);
  const usesTags = /data-chart="tags-/.test(html);
  const toc = headings.filter(h => h.depth === 2)
    .map(h => `<li><a href="#${h.id}">${h.html}</a></li>`).join('');
  const template = await readFile(path.join(web, 'experiments.html'), 'utf8');
  const page = template.replace('<!-- TOC -->', `<ol>${toc}</ol>`)
    .replace('<!-- EXPERIMENTS -->', html)
    .replace('<!-- CHART DATA -->', escapeJson(serialized))
    .replace('<!-- PROBE DATA -->', usesProbes ? escapeJson(await probeData(root)) : 'null')
    .replace('<!-- TAG DATA -->', usesTags ? escapeJson(await tagData(root)) : 'null')
    .replaceAll('{{REPOSITORY}}', REPOSITORY);
  await writeFile(output, page);
}
