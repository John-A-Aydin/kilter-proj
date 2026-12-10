import { cp, mkdir, rm, access, readdir, readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildExperimentsPage } from './experiments-page.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));
await import('./vendor-bluetooth.mjs');
await access(path.join(root, 'public/model/model.onnx')).catch(() => {
  throw new Error('Export a checkpoint first: uv run --frozen --extra web python -m kilter.export_web runs/<run>/best.pt');
});
// Empty dist/ rather than deleting it, so a live-reload server watching it keeps working.
await mkdir(path.join(root, 'dist'), { recursive: true });
for (const entry of await readdir(path.join(root, 'dist'))) await rm(path.join(root, 'dist', entry), { recursive: true, force: true });
await mkdir(path.join(root, 'dist/vendor/ort'), { recursive: true });
// Ship the compiled Bluetooth modules, not their TypeScript sources.
await cp(path.join(root, 'public'), path.join(root, 'dist'), { recursive: true, filter: source => !source.endsWith('.ts') });
await cp(path.join(root, 'src'), path.join(root, 'dist/src'), { recursive: true });
for (const page of ['index.html', 'how.html', 'label.html']) await cp(path.join(root, page), path.join(root, 'dist', page));
await buildExperimentsPage(path.join(root, 'dist/experiments.html'));
// The talk's slides at /presentation/, as a fallback if nothing else works on the day. The HTML
// inlines its figures, so it is the only file the page needs; the PowerPoint export sits beside it.
await mkdir(path.join(root, 'dist/presentation'), { recursive: true });
for (const name of ['index.html', 'presentation.pptx']) {
  await cp(path.join(root, '../presentation', name), path.join(root, 'dist/presentation', name));
}
for (const name of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  await cp(path.join(root, 'node_modules/onnxruntime-web/dist', name), path.join(root, 'dist/vendor/ort', name));
}
await versionAssets(path.join(root, 'dist'));
console.log('Built dist/ with the trained model, local ONNX Runtime assets, and the experiments page.');

// GitHub Pages lets browsers cache files for 10 minutes, so right after a deploy a new page could
// run a cached old script, which can fail on data it does not know. Every page's ./src/ scripts and
// stylesheets, and every relative module a script imports or starts as a worker, get ?v=<hash of all
// of dist/src>, so a page only ever loads the code it was built with. Modules resolve to one URL
// each, so a module imported from two places is still one instance.
export async function versionAssets(dist) {
  const src = path.join(dist, 'src');
  const names = (await readdir(src)).filter(name => /\.(mjs|css)$/.test(name)).sort();
  const hash = createHash('sha256');
  for (const name of names) hash.update(name).update(await readFile(path.join(src, name)));
  const version = hash.digest('hex').slice(0, 12);
  for (const name of names.filter(name => name.endsWith('.mjs'))) {
    const file = path.join(src, name);
    const code = await readFile(file, 'utf8');
    await writeFile(file, code.replace(/(['"])(\.\/[\w-]+\.mjs)\1/g, `$1$2?v=${version}$1`));
  }
  for (const page of (await readdir(dist)).filter(name => name.endsWith('.html'))) {
    const file = path.join(dist, page);
    const html = await readFile(file, 'utf8');
    await writeFile(file, html.replace(/((?:src|href)=")(\.\/src\/[\w-]+\.(?:mjs|css))"/g, `$1$2?v=${version}"`));
  }
  return version;
}
