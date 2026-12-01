import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import test from 'node:test';
import { GENERATION_SERIES, GRADING_METHODS, PROBE_FIGURES, PROBE_MODELS, attentionData, REPOSITORY, TAG_FIGURES, chartData, gradingConfusion, parseCsv, probeData, renderMarkdown, repositoryLink, tagData, trainingCurves } from '../experiments-page.mjs';
import { percent } from '../src/attention.mjs';
import { niceTicks } from '../src/experiments.mjs';
import { SCALE_MAX, agreement, cellMix, count } from '../src/grading-figure.mjs';
import { angleError, shareWithin } from '../src/probes.mjs';

test('relative README links point at the repository on GitHub', () => {
  assert.equal(repositoryLink('compare_models.py'), `${REPOSITORY}/blob/main/experiments/compare_models.py`);
  assert.equal(repositoryLink('../docs/model.md#model'), `${REPOSITORY}/blob/main/docs/model.md#model`);
  assert.equal(repositoryLink('.'), `${REPOSITORY}/blob/main/experiments/`);
  for (const href of ['#model-comparison', 'https://example.com/a', 'mailto:a@b.c']) assert.equal(repositoryLink(href), href);
});

test('markdown gets heading anchors, wrapped tables, and chart placeholders', () => {
  const { html, headings } = renderMarkdown('## Null grade\n\n### Null grade\n\n| a | b |\n| --- | ---: |\n| x | 1 |\n\n<!-- chart: holds-by-grade -->\n');
  assert.deepEqual(headings.map(h => h.id), ['null-grade', 'null-grade-2']);
  assert.match(html, /<div class="table-scroll"><table>/);
  assert.match(html, /<figure class="chart" data-chart="holds-by-grade"><\/figure>/);
});

test('every chart the experiments README places exists, with finite values for every grade', async () => {
  const readme = await readFile(new URL('../../experiments/README.md', import.meta.url), 'utf8');
  const placed = [...readme.matchAll(/<!--\s*chart:\s*([a-z0-9-]+)\s*-->/g)].map(m => m[1]);
  const charts = await chartData();
  assert.ok(placed.length > 0);
  for (const name of placed) {
    const chart = charts[name];
    assert.ok(chart, name);
    if (chart.kind) continue;
    assert.ok(chart.series.length >= 2 && chart.series.length <= 4, `${name} uses the four validated colors at most`);
    for (const series of chart.series) {
      assert.equal(series.values.length, chart.x.length);
      assert.ok(series.values.every(Number.isFinite), `${name}: ${series.name}`);
    }
  }
});

test('the generation charts compare real climbs with all three generators at every sampled grade', async () => {
  const charts = await chartData();
  for (const name of ['generation-holds-by-grade', 'generation-feet-by-grade']) {
    const chart = charts[name];
    assert.deepEqual(chart.series.map(s => s.name), GENERATION_SERIES.map(([, label]) => label));
    assert.deepEqual(chart.x, [2, 5, 8, 11]);
    for (const series of chart.series) assert.ok(series.values.every(v => v >= 0 && v <= 40), `${name}: ${series.name}`);
  }
});

test('the attention data has one causal distribution per token, layer and head, for every climb and mode', async () => {
  const data = await attentionData();
  assert.deepEqual(data.climbs.map(c => c.climb.name), ['Drawing the Priest', 'Digital Discomfort']);
  assert.deepEqual(data.climbs.map(c => c.climb.split), ['test', 'new']);
  assert.equal(data.board.length, 476);
  const holds = new Set(data.board.map(h => h.id));
  for (const { climb, modes } of data.climbs) {
    assert.ok(climb.holds.every(h => holds.has(h.hold)), climb.name);
    assert.deepEqual(Object.keys(modes), ['scratch', 'starts', 'starts_feet']);
    for (const [name, mode] of Object.entries(modes)) {
      const n = mode.tokens.length;
      assert.equal(n, climb.holds.length + 2, `${climb.name} ${name}`);
      assert.equal(mode.attention.length, data.model.layers);
      assert.equal(mode.predictions.length, n);
      for (const layer of mode.attention) {
        assert.equal(layer.length, data.model.heads);
        for (const head of layer) head.forEach((row, query) => {
          assert.equal(row.length, query + 1);
          assert.ok(Math.abs(row.reduce((a, b) => a + b, 0) - 1) < 0.002, `${climb.name} ${name} row ${query}`);
        });
      }
      // Every token after SEP is predicted, and nothing before it.
      const sep = mode.tokens.findIndex(t => t.kind === 'SEP');
      mode.predictions.forEach((p, i) => assert.equal(p === null, i < sep, `${climb.name} ${name} position ${i}`));
    }
  }
  // The new climb is read from a newer snapshot, and no climb in the data has its holds.
  const [, fresh] = data.climbs;
  assert.match(fresh.climb.source.url, /^https:\/\/snapshots\.boardsesh\.com\//);
  assert.deepEqual(fresh.climb.same_holds_as, []);
  const readme = await readFile(new URL('../../experiments/README.md', import.meta.url), 'utf8');
  assert.match(readme, /<!-- chart: attention-climb -->/);
});

test('attention percentages keep small probabilities visible', () => {
  assert.equal(percent(0.6496), '65.0%');
  assert.equal(percent(0.0117), '1.2%');
  assert.equal(percent(0.001), '0.1%');
  assert.equal(percent(0.0002), '0.02%');
  assert.equal(percent(0), '0.0%');
});

test('axis ticks are round and cover the data', () => {
  assert.deepEqual(niceTicks(10.38, 13.57), [10, 11, 12, 13, 14]);
  assert.deepEqual(niceTicks(0, 9.74), [0, 2, 4, 6, 8, 10]);
});

test('the built experiments page links every relative path to GitHub', async () => {
  const page = await readFile(new URL('../dist/experiments.html', import.meta.url), 'utf8');
  const hrefs = [...page.matchAll(/href="([^"]+)"/g)].map(m => m[1]);
  const local = hrefs.filter(h => !/^(https:|#|data:|\.\/(|experiments\.html|how\.html|label\.html|src\/style\.css\?v=\w+|src\/probes\.css\?v=\w+)$)/.test(h));
  assert.deepEqual(local, []);
  assert.doesNotMatch(page, /<!-- (TOC|EXPERIMENTS|CHART DATA|PROBE DATA|TAG DATA) -->|\{\{REPOSITORY\}\}/);
});

test('CSV rows parse the same with Windows line endings, as Python writes them', () => {
  assert.deepEqual(parseCsv('a,b\r\n1,2\r\n'), [{ a: '1', b: '2' }]);
  assert.deepEqual(parseCsv('a,b\n1,2\n'), [{ a: '1', b: '2' }]);
});

test('the README places every probe figure, and the probe data covers every hold for both models', async () => {
  const readme = await readFile(new URL('../../experiments/README.md', import.meta.url), 'utf8');
  for (const view of PROBE_FIGURES) assert.match(readme, new RegExp(`<!-- chart: probe-${view} -->`));
  const data = await probeData();
  assert.deepEqual(data.modelOrder, PROBE_MODELS.map(([key]) => key));
  assert.equal(data.holds.length, 476);
  assert.equal(new Set(data.holds.map(h => h.id)).size, 476);
  assert.equal(data.holds.filter(h => h.grip.length === 1).length, 476);
  // Every hold has a labeled direction, but the 35 kickboard foot chips are left out of the grip task.
  assert.equal(data.holds.filter(h => h.kickboard).length, 35);
  assert.ok(data.holds.filter(h => h.kickboard).every(h => h.type === 'foot'));
  const representations = ['position', 'usage', 'identity', 'hold_vector', 'context'];
  for (const hold of data.holds) {
    assert.match(hold.d, /^M[\d.]+,[\d.]+(L[\d.]+,[\d.]+)+Z$/);
    assert.ok(data.types.includes(hold.type));
    for (const model of data.modelOrder) {
      assert.ok(hold.pc[model].every(Number.isFinite));
      assert.deepEqual(Object.keys(hold.pred[model]), representations);
      for (const prediction of Object.values(hold.pred[model])) {
        assert.ok(data.types.includes(prediction.type) && prediction.p >= 0 && prediction.p <= 1);
        assert.equal(prediction.grip === null, hold.kickboard);
        if (prediction.grip !== null) assert.ok(Number.isFinite(prediction.grip));
      }
    }
    // Position and usage counts do not depend on the model, so their predictions agree.
    for (const name of ['position', 'usage']) assert.deepEqual(hold.pred.lstm[name], hold.pred.transformer[name]);
  }
  for (const model of data.modelOrder) {
    const { mean, handRecall, handF1, confusion } = data.models[model];
    for (const name of ['position', 'usage', 'untrained', 'identity', 'hold_vector', 'context']) {
      for (const metric of ['hand_type_balanced_accuracy', 'hand_type_macro_f1', 'type_balanced_accuracy', 'type_macro_f1', 'grip_mean_error_degrees']) {
        assert.equal(mean[name][metric].values.length, 3, `${model} ${name} ${metric}`);
      }
      assert.equal(handRecall[name].length, 3);
      assert.equal(handF1[name].length, 3);
      assert.equal(confusion[name].length, data.types.length);
    }
  }
});

test('grip angles wrap around the circle', () => {
  assert.equal(angleError(350, 10), 20);
  assert.equal(angleError(0, 180), 180);
  assert.equal(angleError(90, 90), 0);
  assert.equal(shareWithin([0, 10, 50, 90], 45), 0.5);
});

test('the README places every style-tag figure, and the tag data covers exactly the current tags', async () => {
  const readme = await readFile(new URL('../../experiments/README.md', import.meta.url), 'utf8');
  for (const view of TAG_FIGURES) assert.match(readme, new RegExp(`<!-- chart: tags-${view} -->`));
  const data = await tagData();
  // The tag file's header lists the tags in use; results from an older tag set would differ.
  const tagFile = gunzipSync(await readFile(new URL('../../data/training/climb_tags.csv.gz', import.meta.url))).toString();
  assert.deepEqual(data.tags, tagFile.slice(0, tagFile.indexOf('\n')).trim().split(',').slice(1));
  assert.deepEqual(data.seeds, [42, 43, 44]);
  for (const tag of data.tags) {
    const s = data.steering[tag];
    assert.ok(s.off >= 0 && s.off <= 1 && s.on >= 0 && s.on <= 1, tag);
    assert.equal(s.shiftSeeds.length, 3);
    assert.equal(s.statDiff.length, data.stats.length);
    assert.ok(data.auc[tag] > 0 && data.auc[tag] < 1, tag);
  }
  for (const block of Object.values(data.likelihood)) {
    assert.equal(block.seeds.length, 3);
    assert.ok(block.rows >= 10);
  }
  assert.ok(data.correlation > -1 && data.correlation < 1);
});

test('the grading heatmap has a true-by-predicted grade matrix for every method and test subset', async () => {
  const data = await gradingConfusion();
  assert.equal(data.kind, 'grading');
  assert.deepEqual(data.grades, [...Array(17).keys()]);
  assert.deepEqual(data.methods.map(m => m.key), GRADING_METHODS.map(([key]) => key));
  assert.deepEqual(data.subsets.map(s => s.key), ['all', 'more_than_5_ascents', 'more_than_10_ascents', 'more_than_25_ascents']);
  assert.ok(data.methods.some(m => m.key === data.defaultMethod));
  for (const method of data.methods) {
    for (const subset of data.subsets) {
      const matrix = data.counts[method.key][subset.key];
      assert.equal(matrix.length, 17);
      assert.ok(Math.abs(matrix.flat().reduce((a, b) => a + b, 0) - subset.rows) < 0.1, `${method.key} ${subset.key}`);
      assert.ok(Number.isFinite(data.rmse[method.key][subset.key]));
      assert.ok(Number.isFinite(data.mae[method.key][subset.key]));
    }
    // Every method sees the same climbs, so each true-grade row has the same total.
    const totals = data.counts[method.key].all.map(row => row.reduce((a, b) => a + b, 0));
    assert.deepEqual(totals.map(Math.round), data.counts.model_mlp.all.map(row => Math.round(row.reduce((a, b) => a + b, 0))));
  }
  // The best grader is right more often than the training mean.
  assert.ok(agreement(data.counts.model_mlp.all).exact > agreement(data.counts.mean_at_angle.all).exact);
  const readme = await readFile(new URL('../../experiments/README.md', import.meta.url), 'utf8');
  assert.match(readme, /<!-- chart: grading-confusion -->/);
});

test('heatmap cells use one fixed scale, and agreement counts exact and off-by-one predictions', () => {
  assert.equal(cellMix(0), 0);
  assert.equal(cellMix(SCALE_MAX), 100);
  assert.equal(cellMix(0.9), 100);
  assert.ok(cellMix(0.01) > 0 && cellMix(0.01) < cellMix(0.2));
  const result = agreement([[3, 1, 0], [0, 2, 2], [1, 0, 1]]);
  assert.equal(result.total, 10);
  assert.equal(result.exact, 0.6);
  assert.equal(result.withinOne, 0.9);
  assert.equal(count(1900.99999), '1,901');
  assert.equal(count(12.34), '12.3');
});

test('the training curves have finite values at every step of every panel, with training and validation named', async () => {
  const data = await trainingCurves();
  assert.equal(data.kind, 'curves');
  assert.ok(data.methods.length >= 1);
  assert.deepEqual(new Set(data.methods.map(m => m.key)).size, data.methods.length);
  for (const method of data.methods) {
    assert.ok(method.short && method.label && method.note, method.key);
    assert.ok(method.panels.length >= 1, method.key);
    for (const panel of method.panels) {
      assert.ok(panel.x.length >= 2, `${method.key}: ${panel.title}`);
      assert.deepEqual(panel.x, [...panel.x].sort((a, b) => a - b));
      for (const series of panel.series) {
        assert.ok(['Training', 'Validation'].includes(series.name), series.name);
        assert.equal(series.values.length, panel.x.length);
        assert.ok(series.values.every(Number.isFinite), `${method.key}: ${series.name}`);
      }
    }
  }
  const readme = await readFile(new URL('../../experiments/README.md', import.meta.url), 'utf8');
  assert.match(readme, /<!-- chart: training-curves -->/);
});

test('every built page loads its scripts and stylesheets, and every script its modules, at one version', async () => {
  const dist = new URL('../dist/', import.meta.url);
  const versions = new Set();
  for (const page of ['index.html', 'how.html', 'label.html', 'experiments.html']) {
    const html = await readFile(new URL(page, dist), 'utf8');
    const assets = [...html.matchAll(/(?:src|href)="(\.\/src\/[^"]+)"/g)].map(m => m[1]);
    assert.ok(assets.length >= 2, page);
    for (const asset of assets) {
      const match = asset.match(/^\.\/src\/[\w-]+\.(?:mjs|css)\?v=(\w{12})$/);
      assert.ok(match, `${page}: ${asset} has no version`);
      versions.add(match[1]);
    }
  }
  const { readdir } = await import('node:fs/promises');
  for (const name of (await readdir(new URL('src/', dist))).filter(n => n.endsWith('.mjs'))) {
    const code = await readFile(new URL(`src/${name}`, dist), 'utf8');
    for (const [, specifier] of code.matchAll(/['"](\.\/[\w-]+\.mjs[^'"]*)['"]/g)) {
      const match = specifier.match(/\?v=(\w{12})$/);
      assert.ok(match, `${name}: ${specifier} has no version`);
      versions.add(match[1]);
    }
  }
  assert.equal(versions.size, 1);
});
